"""Prepare the SFT data: train/dev/test JSONL + manifest (owner: P1).

Usage, from the repo root:  python -m sft.prepare_sft_data
Output: data/sft/{train,dev,test}.jsonl and data/sft/manifest.json

Pipeline (every step counts what it removes, per rule and per source):
  1. scan: stream both original splits; drop a conversation at the FIRST rule that fires
  2. dedup: exact and near duplicates          (TODO, next block)
  3. split: train/dev/test by cluster, seed     (TODO)
  4. write: JSONL + statistics + manifest       (TODO)
The original train/test split is NOT reused: it shares duplicates across splits.
Two passes keep memory low (8 GB machine): the scan keeps only small per-row
metadata; conversations are re-read from the memory-mapped dataset when written.
"""
from collections import Counter, defaultdict
import hashlib
import os
import random
import re
import unicodedata
import zlib

from datasets import load_dataset
import numpy as np

from sft.chat_template import _load_tokenizer, fits, render

DATASET = "HuggingFaceTB/smol-smoltalk"
REVISION = "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"
LICENSE = "apache-2.0"
ORIGINAL_SPLITS = ("train", "test")
SEED = 1337
DEV_SIZE = 2_000
TEST_SIZE = 2_000
# Clusters larger than this always go to train, so one cluster cannot dominate dev/test.
MAX_EVAL_CLUSTER = 3
# Data variants (e.g. "generic only") are produced by listing whole sources here.
# Main run: empty. A non-empty list is a labelled data-mixture change.
EXCLUDED_SOURCES: tuple[str, ...] = ()

# Rules, in the order they are applied (a conversation is counted under the first that fires).
RULE_ORDER = ("excluded_source", "invalid_structure", "ends_with_user", "too_long",
              "F1_summary_truncated", "F2_non_english", "F4_repeated_reply", "exact_duplicate")


def load_splits() -> dict:
    """Both original splits at the pinned revision (memory-mapped, not loaded in RAM)."""
    return {s: load_dataset(DATASET, split=s, revision=REVISION) for s in ORIGINAL_SPLITS}


# --- Quality rules: definitions from the data council (docs/RICK.md, "Consiglio dati") ---
TERMINAL = re.compile(r"""[.!?"'”’)\]*]\s*$""")
EN_FUNCTION_WORDS = set("the a an and or of to in is are was were be it that this for on with "
                        "as by at from not you your i we they he she have has can will".split())
CODE_CHARS = re.compile(r"[{}();=<>$\[\]]")


def _non_latin_fraction(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(not unicodedata.name(ch, "").startswith("LATIN") for ch in letters) / len(letters)


def _is_non_english(reply: str) -> bool:
    """F2: > 30% non-Latin letters, or a prose reply with almost no English function words."""
    if _non_latin_fraction(reply) > 0.30:
        return True
    words = re.findall(r"[A-Za-z]+", reply.lower())
    if len(words) < 15 or "```" in reply:
        return False
    function_share = sum(w in EN_FUNCTION_WORDS for w in words) / len(words)
    return function_share < 0.06 and len(CODE_CHARS.findall(reply)) / len(reply) < 0.01


def quality_rule(messages: list[dict], subset: str) -> str | None:
    replies = [m["content"] for m in messages if m["role"] == "assistant"]
    if subset == "smol-summarize-20k" and not TERMINAL.search(replies[-1]):
        return "F1_summary_truncated"
    if any(_is_non_english(r) for r in replies):
        return "F2_non_english"
    if max(Counter(r.strip() for r in replies).values()) >= 3:
        return "F4_repeated_reply"
    return None


def check_rules(messages: list[dict], subset: str) -> tuple[str | None, int, int]:
    """Return (first rule in RULE_ORDER that drops it, or None; n_tokens; n_loss_tokens)."""
    if subset in EXCLUDED_SOURCES:
        return "excluded_source", 0, 0
    try:
        ids, mask = render(messages)
    except ValueError as e:
        return ("ends_with_user" if "must end with an assistant" in str(e) else "invalid_structure"), 0, 0
    if not fits(ids):
        return "too_long", len(ids), sum(mask)
    return quality_rule(messages, subset), len(ids), sum(mask)


def _check_batch(batch: dict) -> dict:
    """ds.map worker: rule/n_tokens/n_loss columns for a batch of rows."""
    assert _load_tokenizer().encode_special_tokens  # sanitization active in every worker
    out = {"rule": [], "n_tokens": [], "n_loss": []}
    for messages, subset in zip(batch["messages"], batch["source"]):
        rule, n_tokens, n_loss = check_rules(messages, subset)
        out["rule"].append(rule or "")
        out["n_tokens"].append(n_tokens)
        out["n_loss"].append(n_loss)
    return out


def scan(splits: dict) -> tuple[list[dict], Counter]:
    """Pass 1 (parallel, cached by `datasets`): small record per kept row + drops per (rule, source)."""
    kept, dropped = [], Counter()
    for split, ds in splits.items():
        checked = ds.map(_check_batch, batched=True, batch_size=1000, num_proc=os.cpu_count(),
                         remove_columns=ds.column_names, desc=f"rules on {split}")
        # [:] reads each column once into memory (row-by-row access to a Column hits the disk)
        for idx, (subset, rule, n_tokens, n_loss) in enumerate(
                zip(ds["source"][:], checked["rule"][:], checked["n_tokens"][:], checked["n_loss"][:])):
            if rule:
                dropped[(rule, subset)] += 1
                continue
            kept.append({"split": split, "idx": idx, "subset": subset,
                         "n_tokens": n_tokens, "n_loss": n_loss})
    return kept, dropped


# --- Deduplication ---
WORD = re.compile(r"[^\W_]+")


def normalize(text: str) -> str:
    """Text normalization for duplicate/overlap checks: NFKC, lowercase, words only."""
    return " ".join(WORD.findall(unicodedata.normalize("NFKC", text).lower()))


def prompt_key(messages: list[dict]) -> str:
    """Exact-duplicate key: SHA1 of the normalized prompt side (system + user turns, with roles).

    System is included on purpose: e.g. smollm-rewrite pairs one user text with
    different system instructions, which are different tasks, not duplicates.
    """
    parts = [m["role"] + ": " + normalize(m["content"]) for m in messages if m["role"] != "assistant"]
    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()


def _key_batch(batch: dict) -> dict:
    return {"prompt_key": [prompt_key(msgs) for msgs in batch["messages"]]}


def exact_dedup(splits: dict, kept: list[dict], dropped: Counter) -> list[dict]:
    """Keep the first conversation of each prompt_key group (order: original train, then test, by row)."""
    keys = {split: ds.map(_key_batch, batched=True, batch_size=1000, num_proc=os.cpu_count(),
                          remove_columns=ds.column_names, desc=f"keys {split}")["prompt_key"][:]
            for split, ds in splits.items()}
    first_split, out, cross = {}, [], 0
    for r in kept:
        k = keys[r["split"]][r["idx"]]
        if k in first_split:
            dropped[("exact_duplicate", r["subset"])] += 1
            cross += first_split[k] != r["split"]
            continue
        first_split[k] = r["split"]
        out.append(r)
    print(f"exact duplicates removed: {len(kept) - len(out)} "
          f"({cross} were copies across the ORIGINAL train/test split)")
    return out


# --- Near duplicates: MinHash + LSH on the user side (no removal: clusters go to one split) ---
SHINGLE_WORDS = 5          # shingle = 5 consecutive words, never across message boundaries
NUM_PERM = 128             # MinHash signature length
BANDS, ROWS_PER_BAND = 16, 8
NEAR_DUP_JACCARD = 0.8
PRIME = 4_294_967_291      # largest prime < 2**32, so hash values fit in uint32
_rng = np.random.default_rng(SEED)
_A = _rng.integers(1, 2**31, size=(NUM_PERM, 1), dtype=np.uint64)
_B = _rng.integers(0, 2**31, size=(NUM_PERM, 1), dtype=np.uint64)


def user_shingles(messages: list[dict]) -> np.ndarray:
    """CRC32 of every 5-word shingle of the normalized user turns (system excluded)."""
    hashes = set()
    for m in messages:
        if m["role"] != "user":
            continue
        words = normalize(m["content"]).split()
        if len(words) < SHINGLE_WORDS:          # short message: one shingle (raw text if no words)
            hashes.add(zlib.crc32((" ".join(words) or m["content"].strip()).encode("utf-8")))
            continue
        for i in range(len(words) - SHINGLE_WORDS + 1):
            hashes.add(zlib.crc32(" ".join(words[i:i + SHINGLE_WORDS]).encode("utf-8")))
    return np.fromiter(hashes, dtype=np.uint64)


def minhash(shingles: np.ndarray) -> np.ndarray:
    """128 minima of h_k(x) = (a_k * x + b_k) mod PRIME over the shingles."""
    return ((_A * shingles[None, :] + _B) % PRIME).min(axis=1).astype(np.uint32)


def _minhash_batch(batch: dict) -> dict:
    return {"minhash": [minhash(user_shingles(msgs)) for msgs in batch["messages"]]}


def _find(parent: np.ndarray, i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]           # path halving
        i = parent[i]
    return i


def near_dup_clusters(splits: dict, kept: list[dict]) -> None:
    """Set r["cluster"] for every kept row: rows with estimated Jaccard >= 0.8 share a cluster."""
    sig = {split: np.asarray(ds.map(_minhash_batch, batched=True, batch_size=1000, num_proc=os.cpu_count(),
                                    remove_columns=ds.column_names, desc=f"minhash {split}")
                             .with_format("numpy")["minhash"][:]) for split, ds in splits.items()}
    S = np.stack([sig[r["split"]][r["idx"]] for r in kept]).astype(np.uint32)  # (n_kept, NUM_PERM)
    del sig
    parent = np.arange(len(kept))
    for b in range(BANDS):
        band = np.ascontiguousarray(S[:, b * ROWS_PER_BAND:(b + 1) * ROWS_PER_BAND])
        row_bytes = np.dtype((np.void, band.dtype.itemsize * band.shape[1]))   # one band row = one key
        keys = band.view(row_bytes).ravel()
        assert len(keys) == len(kept)
        _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
        order = np.argsort(inverse, kind="stable")             # rows grouped by bucket
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        for start, count in zip(starts[counts > 1], counts[counts > 1]):   # only shared buckets
            members = order[start:start + count]
            # candidates: compare with the bucket's first member, merge if similar enough
            est = (S[members[1:]] == S[members[0]]).mean(axis=1)
            for j in members[1:][est >= NEAR_DUP_JACCARD]:
                ra, rb = _find(parent, members[0]), _find(parent, j)
                if ra != rb:
                    parent[rb] = ra
    roots = np.array([_find(parent, i) for i in range(len(kept))])
    for r, root in zip(kept, roots):
        r["cluster"] = int(root)
    sizes = Counter(roots.tolist())
    multi = [s for s in sizes.values() if s > 1]
    print(f"near-dup clusters (size > 1): {len(multi)}, rows in them: {sum(multi)}, "
          f"largest: {max(multi, default=1)}")


# --- Split by cluster ---
def assign_splits(kept: list[dict]) -> None:
    """Set r["out_split"] in {"train", "dev", "test"}; a cluster never spans two splits.

    Clusters are shuffled with SEED; dev, then test, are filled to exactly
    DEV_SIZE / TEST_SIZE using only clusters with <= MAX_EVAL_CLUSTER rows.
    Everything else (including every larger cluster) goes to train.
    """
    clusters = defaultdict(list)
    for r in kept:
        clusters[r["cluster"]].append(r)
    order = sorted(clusters)                    # deterministic order before shuffling
    random.Random(SEED).shuffle(order)
    targets = [("dev", DEV_SIZE), ("test", TEST_SIZE)]
    filled = {"dev": 0, "test": 0}
    for cid in order:
        members = clusters[cid]
        out = "train"
        if len(members) <= MAX_EVAL_CLUSTER:
            for name, size in targets:
                if filled[name] + len(members) <= size:
                    out = name
                    filled[name] += len(members)
                    break
        for r in members:
            r["out_split"] = out
    assert filled == {"dev": DEV_SIZE, "test": TEST_SIZE}, filled
    spans = defaultdict(set)
    for r in kept:
        spans[r["cluster"]].add(r["out_split"])
    assert all(len(s) == 1 for s in spans.values()), "a cluster spans two splits"


def print_split_summary(kept: list[dict]) -> None:
    by = defaultdict(list)
    for r in kept:
        by[r["out_split"]].append(r)
    for name in ("train", "dev", "test"):
        rows = by[name]
        top = Counter(r["subset"] for r in rows).most_common(3)
        shares = ", ".join(f"{s} {100 * c / len(rows):.1f}%" for s, c in top)
        print(f"  {name:5} {len(rows):>7} conv, {sum(r['n_tokens'] for r in rows):>11,} input tok, "
              f"{sum(r['n_loss'] for r in rows):>11,} loss tok | {shares}")


def print_drops(dropped: Counter) -> None:
    by_rule = Counter()
    for (rule, _), n in dropped.items():
        by_rule[rule] += n
    for rule in RULE_ORDER:
        top = sorted(((s, c) for (r, s), c in dropped.items() if r == rule), key=lambda x: -x[1])[:3]
        print(f"  {rule:22} {by_rule[rule]:>7}   top sources: {top}")


def main() -> None:
    splits = load_splits()
    kept, dropped = scan(splits)
    kept = exact_dedup(splits, kept, dropped)
    near_dup_clusters(splits, kept)
    assign_splits(kept)
    print(f"kept {len(kept)}, dropped {sum(dropped.values())}")
    print_drops(dropped)
    print_split_summary(kept)


if __name__ == "__main__":
    main()
