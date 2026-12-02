"""SFT data for sft_train.py (owner: P2).

Input: a directory with {train,dev,test}.jsonl and manifest.json as written by
sft/prepare_sft_data.py (or by sft/make_mock_data.py for the mock). Every line
is {"id", "source", "messages"}; conversations are tokenized ONLY through
sft.chat_template.render().

Conventions (agreed with P1, see chat_template.py):
    ids, mask = render(messages)          # mask aligned with ids
    x = ids[:-1]   y = ids[1:]   loss on y where mask[1:] == 1
    len(ids) <= 2048, so every row has <= 2047 input positions.

Batching: one conversation per row, right padding. No packing, so no
attention ever crosses conversations. Padding positions never carry loss and,
because attention is causal and padding is on the right, real positions never
attend to padding. Padding cost is kept small by length bucketing *inside* an
optimizer update: the update's conversations are fixed first (random order per
epoch) and only then sorted by length and cut into microbatches. The set of
conversations in an update therefore does not depend on the microbatch size.

Token counters (see docs/PROTOCOL.md, "What counts as a token"):
    input tokens (non-padding) = len(ids) - 1 per conversation (positions the
        model reads and predicts from; P1's manifest counts len(ids), i.e. +1
        <|bos|> per conversation, before the shift)
    loss tokens = positions with loss (sum of mask[1:] in "assistant" mode)
    padded positions = rows x padded length actually computed
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

from sft import chat_template

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SPLITS = ("train", "dev", "test")
LOSS_MODES = ("assistant", "all")
# Input id written into padding positions. Any valid id works: padding is to
# the right of every real token (causal attention) and never has loss.
PAD_INPUT_ID = 0
CACHE_VERSION = 1
MAX_INPUT_POSITIONS = chat_template.MAX_LEN - 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def verify_data_dir(data_dir: Path, splits: tuple[str, ...]) -> dict:
    """Check every requested JSONL against manifest.json; return provenance hashes.

    A mismatch is an error: the data must be the exact frozen bytes the
    manifest describes (regenerate or re-copy them, never edit the manifest).
    """
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    out = {"data_dir": str(data_dir), "manifest_sha256": sha256_file(manifest_path), "files": {}}
    for split in splits:
        name = f"{split}.jsonl"
        path = data_dir / name
        if not path.exists():
            raise FileNotFoundError(f"missing {path}")
        if name not in files or "sha256" not in files[name]:
            raise ValueError(f"{manifest_path} has no sha256 for {name}")
        actual = sha256_file(path)
        if actual != files[name]["sha256"]:
            raise ValueError(
                f"SHA256 mismatch for {path}: manifest {files[name]['sha256']}, file {actual}. "
                "Regenerate the data; do not edit the manifest."
            )
        out["files"][name] = actual
    tmpl = manifest.get("chat_template", {})
    out["manifest_chat_template_version"] = tmpl.get("version")
    out["dataset"] = manifest.get("dataset", {}).get("name")
    out["dataset_revision"] = manifest.get("dataset", {}).get("revision")
    return out


def template_fingerprint() -> str:
    """Hash of the chat template source and the frozen tokenizer used to render."""
    h = hashlib.sha256()
    h.update(Path(chat_template.__file__).read_bytes())
    h.update(chat_template.TOKENIZER_PATH.read_bytes())
    return h.hexdigest()


def _render_line(line: str):
    row = json.loads(line)
    ids, mask = chat_template.render(row["messages"])
    return np.asarray(ids, dtype=np.uint16), np.asarray(mask, dtype=np.uint8)


@dataclass
class SFTSplit:
    """All conversations of one split as flat arrays (uint16 ids, uint8 mask)."""

    name: str
    tokens: np.ndarray
    mask: np.ndarray
    offsets: np.ndarray  # int64, len n + 1

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @property
    def lengths(self) -> np.ndarray:
        """len(ids) per conversation."""
        return np.diff(self.offsets)

    @property
    def input_lengths(self) -> np.ndarray:
        """Input positions per conversation: len(ids) - 1."""
        return self.lengths - 1

    def conversation(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.tokens[a:b], self.mask[a:b]

    def loss_counts(self, loss_on: str) -> np.ndarray:
        """Loss tokens per conversation under the given mode."""
        if loss_on == "all":
            return self.input_lengths.copy()
        # mask[0] is <|bos|> = 0, so sum(mask[1:]) == sum(mask).
        csum = np.concatenate(([0], np.cumsum(self.mask, dtype=np.int64)))
        return csum[self.offsets[1:]] - csum[self.offsets[:-1]]

    def validate(self) -> None:
        lengths = self.lengths
        if len(self) == 0:
            raise ValueError(f"{self.name}: no conversations")
        if lengths.min() < 2:
            raise ValueError(f"{self.name}: a conversation has fewer than 2 tokens")
        if lengths.max() > chat_template.MAX_LEN:
            raise ValueError(f"{self.name}: a conversation exceeds {chat_template.MAX_LEN} tokens")
        if self.mask[self.offsets[:-1]].any():
            raise ValueError(f"{self.name}: loss_mask[0] must be 0 (<|bos|> is never a target)")
        if (self.loss_counts("assistant") == 0).any():
            raise ValueError(f"{self.name}: a conversation has an all-zero loss_mask")


def build_split(path: Path, name: str, workers: int) -> SFTSplit:
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    if workers > 1:
        ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context()
        with ctx.Pool(workers) as pool:
            rendered = list(pool.imap(_render_line, lines, chunksize=256))
    else:
        rendered = [_render_line(line) for line in lines]
    del lines
    lengths = np.fromiter((len(ids) for ids, _ in rendered), dtype=np.int64, count=len(rendered))
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    tokens = np.concatenate([ids for ids, _ in rendered]) if rendered else np.empty(0, np.uint16)
    mask = np.concatenate([m for _, m in rendered]) if rendered else np.empty(0, np.uint8)
    return SFTSplit(name, tokens, mask, offsets)


def load_split(data_dir: Path, name: str, file_sha256: str, cache_dir: Path | None,
               workers: int, log=print) -> SFTSplit:
    """Render a split once and cache the arrays (keyed by data + template + tokenizer hash)."""
    key = sha256_json({"v": CACHE_VERSION, "file": file_sha256,
                       "template": template_fingerprint()})[:20]
    cache = None if cache_dir is None else cache_dir / f"{name}-{key}.npz"
    if cache is not None and cache.exists():
        with np.load(cache) as z:
            split = SFTSplit(name, z["tokens"], z["mask"], z["offsets"])
        log(f"loaded {name}: {len(split):,} conversations from cache {cache}")
    else:
        split = build_split(data_dir / f"{name}.jsonl", name, workers)
        log(f"rendered {name}: {len(split):,} conversations with {workers} workers")
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(cache.name + f".{os.getpid()}.tmp")
            with open(tmp, "wb") as f:
                np.savez(f, tokens=split.tokens, mask=split.mask, offsets=split.offsets)
            os.replace(tmp, cache)
    split.validate()
    return split


def round_up(n: int, multiple: int) -> int:
    return ((n + multiple - 1) // multiple) * multiple


def plan_epoch(input_lengths: np.ndarray, pool: np.ndarray, seed: int, epoch: int,
               tokens_per_update: int) -> list[np.ndarray]:
    """Shuffle `pool` (conversation indices) and cut it into optimizer updates.

    An update closes as soon as its non-padding input tokens reach
    tokens_per_update. The last update of an epoch may be smaller; it is kept
    (its loss is still normalized by its own loss-token count).
    """
    rng = np.random.default_rng([seed, epoch])
    order = pool[rng.permutation(len(pool))]
    updates, start, acc = [], 0, 0
    lens = input_lengths[order]
    for i, n in enumerate(lens):
        acc += int(n)
        if acc >= tokens_per_update:
            updates.append(order[start:i + 1])
            start, acc = i + 1, 0
    if start < len(order):
        updates.append(order[start:])
    return updates


def split_microbatches(update: np.ndarray, input_lengths: np.ndarray, microbatch_tokens: int,
                       pad_multiple: int) -> list[tuple[np.ndarray, int]]:
    """Length bucketing inside one update: longest first, rows x padded_len <= budget."""
    if microbatch_tokens < round_up(MAX_INPUT_POSITIONS, pad_multiple):
        raise ValueError("microbatch_tokens must hold at least one maximum-length conversation")
    lens = input_lengths[update]
    order = update[np.lexsort((update, -lens))]  # length descending, index ascending
    out, rows, pad_len = [], [], 0
    for idx in order:
        if rows and (len(rows) + 1) * pad_len > microbatch_tokens:
            out.append((np.asarray(rows, dtype=np.int64), pad_len))
            rows = []
        if not rows:  # first row is the longest of its microbatch
            pad_len = round_up(int(input_lengths[idx]), pad_multiple)
        rows.append(int(idx))
    if rows:
        out.append((np.asarray(rows, dtype=np.int64), pad_len))
    return out


@dataclass
class Microbatch:
    x: torch.Tensor          # [B, T] int64 inputs, PAD_INPUT_ID on padding
    loss_index: torch.Tensor  # [n] int64 flat positions (into B*T) that carry loss
    targets: torch.Tensor     # [n] int64 target ids at those positions
    rows: int
    padded_positions: int
    input_tokens: int
    loss_tokens: int


def collate(split: SFTSplit, rows: np.ndarray, pad_len: int, loss_on: str) -> Microbatch:
    """Build x = ids[:-1] (right padded), and the flat (position, target) pairs with loss.

    Loss positions are those where the *target* y = ids[1:] has mask[1:] == 1
    ("assistant") or every real target ("all"). Padding never has loss.
    """
    if loss_on not in LOSS_MODES:
        raise ValueError(f"loss_on must be one of {LOSS_MODES}")
    b = len(rows)
    x = np.full((b, pad_len), PAD_INPUT_ID, dtype=np.int64)
    index_parts, target_parts = [], []
    input_tokens = 0
    for r, i in enumerate(rows):
        ids, mask = split.conversation(int(i))
        n = len(ids) - 1
        if n > pad_len:
            raise ValueError("conversation longer than its microbatch padding")
        x[r, :n] = ids[:-1]
        y = ids[1:].astype(np.int64)
        pos = np.arange(n) if loss_on == "all" else np.flatnonzero(mask[1:])
        index_parts.append(r * pad_len + pos)
        target_parts.append(y[pos])
        input_tokens += n
    loss_index = np.concatenate(index_parts) if index_parts else np.empty(0, np.int64)
    targets = np.concatenate(target_parts) if target_parts else np.empty(0, np.int64)
    return Microbatch(torch.from_numpy(x), torch.from_numpy(loss_index.astype(np.int64)),
                      torch.from_numpy(targets), b, b * pad_len, input_tokens, len(targets))


def subset_indices(n: int, k: int | None, seed: int) -> np.ndarray:
    """All indices, or a fixed random subset of k (sorted), for pilots/checks."""
    if not k or k >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng([seed, 7_919])
    return np.sort(rng.choice(n, size=k, replace=False)).astype(np.int64)
