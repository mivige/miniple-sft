"""Prepare the SFT data: train/dev/test JSONL + manifest (owner: P1).

Usage, from the repo root:  python -m sft.prepare_sft_data
Output: data/sft/{train,dev,test}.jsonl and data/sft/manifest.json

Pipeline (every step counts what it removes, per rule and per source):
  1. scan: stream both original splits; drop a conversation at the FIRST rule in
     RULE_ORDER that fires (structure, length, quality, benchmark overlap)
  2. dedup: exact duplicates removed; near duplicates clustered (not removed)
  3. split: train/dev/test by cluster, seed
  4. write: JSONL + statistics, re-read and verify, then manifest
The original train/test split is NOT reused: it shares duplicates across splits.
Two passes keep memory low (8 GB machine): the scan keeps only small per-row
metadata; conversations are re-read from the memory-mapped dataset when written.
"""
from collections import Counter, defaultdict
import hashlib
import json
import os
import subprocess
from pathlib import Path
import random
import re
import unicodedata
import zlib

from datasets import load_dataset
import numpy as np

from sft import chat_template
from sft.chat_template import TOKENIZER_PATH, _load_tokenizer, fits, render

# Cache key for every ds.map below: SHA256 of the code and tokenizer that produce the results.
# Without it, `datasets` identifies an imported function only by its NAME and can silently
# return stale results after a rule changes (observed while building block E).
SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes() + Path(chat_template.__file__).read_bytes()
                             + TOKENIZER_PATH.read_bytes()).hexdigest()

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
# Main run: empty. A non-empty list is a labelled data-mixture change, written to its own folder.
EXCLUDED_SOURCES: tuple[str, ...] = ()
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / (
    "sft" if not EXCLUDED_SOURCES else "sft_without_" + "_".join(sorted(EXCLUDED_SOURCES)))
OUT_SPLITS = ("train", "dev", "test")
TEMPLATE_VERSION = "v0"

# Rules, in the order they are applied (a conversation is counted under the first that fires).
RULE_ORDER = ("excluded_source", "invalid_structure", "ends_with_user", "too_long",
              "F1_summary_truncated", "F2_non_english", "F4_repeated_reply",
              "bench_hellaswag", "bench_piqa", "bench_arc_easy", "bench_arc_challenge",
              "bench_gsm8k_test", "exact_duplicate")

# Benchmark decontamination: same datasets/revisions/splits as scripts/evaluate.py
# (+ GSM8K). A conversation is dropped if any message shares a 13-gram with any item.
# TODO(P3): add the frozen IFEval subset and the preregistered prompt set here.
NGRAM = 13
BENCHMARKS = {
    "hellaswag": ("Rowan/hellaswag", None, "validation", "218ec52e09a7e7462a5400043bb9a69a41d06b76"),
    "piqa": ("baber/piqa", None, "validation", "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1"),
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy", "test", "210d026faf9955653af8916fad021475a3f00453"),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge", "test", "210d026faf9955653af8916fad021475a3f00453"),
    "gsm8k_test": ("openai/gsm8k", "main", "test", "740312add88f781978c0658806c59bc2815b9866"),
}
# GSM8K train is not an evaluation set: overlapping conversations are only counted (tagged).
GSM8K_TRAIN = ("openai/gsm8k", "main", "train", "740312add88f781978c0658806c59bc2815b9866")


def load_splits() -> dict:
    """Both original splits at the pinned revision (memory-mapped, not loaded in RAM)."""
    return {s: load_dataset(DATASET, split=s, revision=REVISION) for s in ORIGINAL_SPLITS}


def cached_map(ds, fn, name: str):
    """Parallel ds.map whose cache is invalidated by ANY change to the code (SOURCE_HASH)."""
    fingerprint = hashlib.sha256(f"{ds._fingerprint}|{name}|{SOURCE_HASH}".encode()).hexdigest()[:32]
    return ds.map(fn, batched=True, batch_size=1000, num_proc=os.cpu_count(),
                  remove_columns=ds.column_names, new_fingerprint=fingerprint, desc=name)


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


def _segments(name: str, row: dict) -> list[str]:
    """Texts to protect for one benchmark item: question/context + EVERY candidate answer."""
    if name == "hellaswag":
        return [row["ctx"] + " " + ending for ending in row["endings"]]
    if name == "piqa":
        return [row["goal"] + " " + row["sol1"], row["goal"] + " " + row["sol2"]]
    if name.startswith("arc"):
        return [row["question"]] + [row["question"] + " " + c for c in row["choices"]["text"]]
    return [row["question"], row["answer"]]                       # gsm8k


def ngram_hashes(text: str) -> set[int]:
    """64-bit hashes of the normalized 13-grams of a text (none if it has < 13 words)."""
    w = normalize(text).split()
    return {int.from_bytes(hashlib.blake2b(" ".join(w[i:i + NGRAM]).encode("utf-8"), digest_size=8).digest(), "little")
            for i in range(len(w) - NGRAM + 1)}


_BENCH_CACHE: dict[str, set[int]] = {}


def benchmark_ngrams() -> dict[str, set[int]]:
    """13-gram hash sets per benchmark, built once from the pinned revisions.

    Must be called in the MAIN process before ds.map(num_proc=...): workers are
    forked, and calling load_dataset inside a forked worker crashes it on macOS
    (verified: lazy loading in workers -> "subprocess abruptly died"; preloading
    in the parent -> OK). Forked workers inherit the filled cache.
    """
    if not _BENCH_CACHE:
        for name, (repo, config, split, revision) in {**BENCHMARKS, "gsm8k_train": GSM8K_TRAIN}.items():
            grams = set()
            for row in load_dataset(repo, config, split=split, revision=revision):
                for segment in _segments(name, row):
                    grams |= ngram_hashes(segment)
            _BENCH_CACHE[name] = grams
    return _BENCH_CACHE


def benchmark_hits(messages: list[dict]) -> list[str]:
    """Benchmarks sharing at least one 13-gram with any message (every role)."""
    grams = set().union(*(ngram_hashes(m["content"]) for m in messages))
    return [name for name, bench in benchmark_ngrams().items() if not grams.isdisjoint(bench)]


def check_rules(messages: list[dict], subset: str) -> tuple[str | None, int, int, bool]:
    """(first rule in RULE_ORDER that drops it, or None; n_tokens; n_loss; touches GSM8K train)."""
    if subset in EXCLUDED_SOURCES:
        return "excluded_source", 0, 0, False
    try:
        ids, mask = render(messages)
    except ValueError as e:
        return ("ends_with_user" if "must end with an assistant" in str(e) else "invalid_structure"), 0, 0, False
    if not fits(ids):
        return "too_long", len(ids), sum(mask), False
    rule = quality_rule(messages, subset)
    if rule:
        return rule, len(ids), sum(mask), False
    hits = benchmark_hits(messages)
    for name in BENCHMARKS:                    # fixed order: first matching benchmark is reported
        if name in hits:
            return f"bench_{name}", len(ids), sum(mask), False
    return None, len(ids), sum(mask), "gsm8k_train" in hits


def _check_batch(batch: dict) -> dict:
    """ds.map worker: rule/n_tokens/n_loss/gsm8k_train columns for a batch of rows."""
    assert _load_tokenizer().encode_special_tokens  # sanitization active in every worker
    out = {"rule": [], "n_tokens": [], "n_loss": [], "gsm8k_train": []}
    for messages, subset in zip(batch["messages"], batch["source"]):
        rule, n_tokens, n_loss, gsm8k_train = check_rules(messages, subset)
        out["rule"].append(rule or "")
        out["n_tokens"].append(n_tokens)
        out["n_loss"].append(n_loss)
        out["gsm8k_train"].append(gsm8k_train)
    return out


def scan(splits: dict) -> tuple[list[dict], Counter]:
    """Pass 1 (parallel, cached by `datasets`): small record per kept row + drops per (rule, source)."""
    kept, dropped = [], Counter()
    benchmark_ngrams()     # load benchmarks in the parent BEFORE forking workers (see docstring)
    for split, ds in splits.items():
        checked = cached_map(ds, _check_batch, f"rules-{split}")
        # [:] reads each column once into memory (row-by-row access to a Column hits the disk)
        for idx, (subset, rule, n_tokens, n_loss, gsm8k_train) in enumerate(
                zip(ds["source"][:], checked["rule"][:], checked["n_tokens"][:], checked["n_loss"][:],
                    checked["gsm8k_train"][:])):
            if rule:
                dropped[(rule, subset)] += 1
                continue
            kept.append({"split": split, "idx": idx, "subset": subset,
                         "n_tokens": n_tokens, "n_loss": n_loss, "gsm8k_train": gsm8k_train})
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


def exact_dedup(splits: dict, kept: list[dict], dropped: Counter) -> tuple[list[dict], dict]:
    """Keep the first conversation of each prompt_key group (order: original train, then test, by row)."""
    keys = {split: cached_map(ds, _key_batch, f"keys-{split}")["prompt_key"][:]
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
    return out, {"removed": len(kept) - len(out), "copies_across_original_split": cross}


# --- Near duplicates: MinHash + LSH on the user side (no removal: clusters go to one split) ---
SHINGLE_WORDS = 5          # shingle = 5 consecutive words, never across message boundaries
NUM_PERM = 128             # MinHash signature length
BANDS, ROWS_PER_BAND = 16, 8
NEAR_DUP_JACCARD = 0.8     # definition of a near duplicate
# Merge threshold on the MinHash ESTIMATE: below 0.8 on purpose, because the estimate has a
# standard error of ~0.035 with 128 permutations. Over-merging only keeps more rows together.
MERGE_ESTIMATE = 0.75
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
    if not hashes:                              # no user text at all (only in rows dropped earlier)
        hashes.add(0)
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


def near_dup_clusters(splits: dict, kept: list[dict]) -> dict:
    """Set r["cluster"] for every kept row: rows with estimated Jaccard >= 0.8 share a cluster."""
    sig = {split: np.asarray(cached_map(ds, _minhash_batch, f"minhash-{split}")
                             .with_format("numpy")["minhash"][:]) for split, ds in splits.items()}
    S = np.stack([sig[r["split"]][r["idx"]] for r in kept]).astype(np.uint32)  # (n_kept, NUM_PERM)
    del sig
    roots = cluster_signatures(S)
    for r, root in zip(kept, roots):
        r["cluster"] = int(root)
    sizes = Counter(roots.tolist())
    multi = [s for s in sizes.values() if s > 1]
    print(f"near-dup clusters (size > 1): {len(multi)}, rows in them: {sum(multi)}, "
          f"largest: {max(multi, default=1)}")
    return {"clusters_with_more_than_one": len(multi), "conversations_in_them": sum(multi),
            "largest_cluster": max(multi, default=1)}


def cluster_signatures(S: np.ndarray) -> np.ndarray:
    """LSH + union-find on MinHash signatures S (n, NUM_PERM): returns a cluster root per row."""
    parent = np.arange(len(S))
    for b in range(BANDS):
        band = np.ascontiguousarray(S[:, b * ROWS_PER_BAND:(b + 1) * ROWS_PER_BAND])
        row_bytes = np.dtype((np.void, band.dtype.itemsize * band.shape[1]))   # one band row = one key
        keys = band.view(row_bytes).ravel()
        assert len(keys) == len(S)
        _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
        order = np.argsort(inverse, kind="stable")             # rows grouped by bucket
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        for start, count in zip(starts[counts > 1], counts[counts > 1]):   # only shared buckets
            members = order[start:start + count]
            # ALL pairs in the bucket (buckets are small: <= ~600 rows, ~3.7M pairs in total).
            # Comparing only with the first member missed pairs (found by an exact-Jaccard check).
            M = S[members]
            est = (M[:, None, :] == M[None, :, :]).mean(axis=2)
            ii, jj = np.nonzero(np.triu(est >= MERGE_ESTIMATE, k=1))
            for a, b in zip(members[ii], members[jj]):
                ra, rb = _find(parent, a), _find(parent, b)
                if ra != rb:
                    parent[rb] = ra
    return np.array([_find(parent, i) for i in range(len(S))])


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


# --- Block F1: write JSONL + per-split statistics ---
def row_id(subset: str, split: str, idx: int) -> str:
    """Stable id: <source subset>:orig_<original smol-smoltalk split>:<row index>."""
    return f"{subset}:orig_{split}:{idx:06d}"


def write_jsonl(splits: dict, kept: list[dict]) -> None:
    """Pass 2: stream the original splits in order and write each kept row to its output file.

    Rows keep the original dataset order inside each file (the trainer shuffles).
    Files are written as .tmp and renamed only when complete.
    """
    dest = {(r["split"], r["idx"]): r for r in kept}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = {s: OUT_DIR / f"{s}.jsonl.tmp" for s in OUT_SPLITS}
    files = {s: p.open("w", encoding="utf-8") for s, p in tmp.items()}
    try:
        for split, ds in splits.items():
            idx = 0
            for batch in ds.iter(batch_size=1000):                 # sequential read: fast
                for messages, subset in zip(batch["messages"], batch["source"]):
                    r = dest.get((split, idx))
                    if r is not None:
                        r["n_messages"] = len(messages)
                        r["n_assistant"] = sum(m["role"] == "assistant" for m in messages)
                        r["has_system"] = messages[0]["role"] == "system"
                        line = {"id": row_id(subset, split, idx), "source": f"{DATASET}@{REVISION}",
                                "messages": [{"role": m["role"], "content": m["content"]} for m in messages]}
                        files[r["out_split"]].write(json.dumps(line, ensure_ascii=False) + "\n")
                    idx += 1
    finally:
        for f in files.values():
            f.close()
    for s, p in tmp.items():
        p.replace(OUT_DIR / f"{s}.jsonl")


def split_stats(kept: list[dict]) -> dict:
    """Per split: conversations, turns, non-padding input tokens, assistant loss tokens, lengths."""
    out = {}
    for s in OUT_SPLITS:
        rows = [r for r in kept if r["out_split"] == s]
        lengths = np.array([r["n_tokens"] for r in rows])
        out[s] = {
            "conversations": len(rows),
            "messages": sum(r["n_messages"] for r in rows),
            "assistant_turns": sum(r["n_assistant"] for r in rows),
            "with_system_message": sum(r["has_system"] for r in rows),
            "input_tokens_non_padding": int(lengths.sum()),
            "assistant_loss_tokens": sum(r["n_loss"] for r in rows),
            "length_tokens": {"min": int(lengths.min()), "p50": int(np.percentile(lengths, 50)),
                              "p90": int(np.percentile(lengths, 90)), "p99": int(np.percentile(lengths, 99)),
                              "max": int(lengths.max()), "mean": round(float(lengths.mean()), 1)},
            "by_source": dict(Counter(r["subset"] for r in rows).most_common()),
            "gsm8k_train_overlap_tagged": sum(r["gsm8k_train"] for r in rows),
        }
    return out


def file_info(path: Path) -> dict:
    """SHA256, size and line count, read in 16 MB blocks (train.jsonl is ~1.8 GB)."""
    h, size, lines = hashlib.sha256(), 0, 0
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
            size += len(block)
            lines += block.count(b"\n")
    return {"sha256": h.hexdigest(), "bytes": size, "lines": lines}


def write_gsm8k_tagged(kept: list[dict]) -> Path:
    """Ids of kept conversations sharing a 13-gram with GSM8K TRAIN (kept, only labelled)."""
    path = OUT_DIR / "gsm8k_train_overlap_ids.txt"
    ids = sorted(row_id(r["subset"], r["split"], r["idx"]) for r in kept if r["gsm8k_train"])
    path.write_text("".join(i + "\n" for i in ids), encoding="utf-8")
    return path


# --- Block F2: verify the written files, then write the manifest ---
def verify_outputs(stats: dict) -> None:
    """Re-read the JSONL files and check what the manifest promises (streamed: low memory).

    - schema {id, source, messages}; line counts match the statistics;
    - ids unique and disjoint across splits; no exact prompt duplicate across splits;
    - every dev/test row and a 0.5% sample of train still render and fit in MAX_LEN.
    """
    rng = random.Random(SEED)
    ids, keys = {}, {}
    for s in OUT_SPLITS:
        ids[s], keys[s], to_render = set(), set(), []
        with (OUT_DIR / f"{s}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                assert set(row) == {"id", "source", "messages"}, row.keys()
                ids[s].add(row["id"])
                keys[s].add(prompt_key(row["messages"]))
                if s != "train" or rng.random() < 0.005:
                    to_render.append(row["messages"])
        assert len(ids[s]) == stats[s]["conversations"], (s, len(ids[s]))
        for messages in to_render:
            rendered, mask = render(messages)
            assert fits(rendered) and sum(mask) > 0
        print(f"verified {s}: {len(ids[s])} rows, {len(to_render)} re-rendered")
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert not ids[a] & ids[b], f"ids shared by {a}/{b}"
        assert not keys[a] & keys[b], f"exact prompt duplicates shared by {a}/{b}"


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=OUT_DIR.parent.parent, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes_in_sft": git("status", "--porcelain", "--", "sft").splitlines()}


def write_manifest(splits: dict, dropped: Counter, exact: dict, near: dict, stats: dict) -> None:
    by_rule = defaultdict(dict)
    for (rule, subset), n in sorted(dropped.items()):
        by_rule[rule][subset] = n
    manifest = {
        "created_by": "python -m sft.prepare_sft_data",
        "source_hash_sha256": SOURCE_HASH,
        "git": git_state(),
        "dataset": {"name": DATASET, "revision": REVISION, "license": LICENSE,
                    "original_rows": {s: len(ds) for s, ds in splits.items()},
                    "note": "original train+test pooled and re-split (original split shares duplicates)"},
        "tokenizer": {"path": "baselines/validation/tokenizer.json",
                      "sha256": hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest()},
        "chat_template": {"module": "sft/chat_template.py", "version": TEMPLATE_VERSION,
                          "max_len_tokens": chat_template.MAX_LEN},
        "format": {"line": {"id": "str", "source": "<dataset>@<revision>", "messages": "[{role, content}]"},
                   "id": "<source subset>:orig_<original split>:<row index>",
                   "messages": "as in the source; a leading system message is merged by render()"},
        "rules": {"order": list(RULE_ORDER), "excluded_sources": list(EXCLUDED_SOURCES),
                  "dropped_by_rule_and_source": by_rule, "dropped_total": sum(dropped.values())},
        "dedup": {
            "exact": {"key": "SHA1 of normalized system + user turns (with roles)", **exact},
            "near": {"method": "MinHash + LSH on normalized user turns; all pairs in each shared bucket "
                               "compared; clusters assigned to one split, not removed",
                     "shingle_words": SHINGLE_WORDS, "num_perm": NUM_PERM, "bands": BANDS,
                     "rows_per_band": ROWS_PER_BAND, "jaccard_threshold": NEAR_DUP_JACCARD,
                     "merge_threshold_on_estimate": MERGE_ESTIMATE, **near},
            "normalization": "NFKC, lowercase, words [^\\W_]+",
        },
        "decontamination": {
            "ngram": NGRAM, "scope": "every message, every role; item = question/context + every candidate answer",
            "limitation": "a benchmark text with fewer than 13 words cannot be matched on its own",
            "benchmarks": {n: dict(zip(("repo", "config", "split", "revision"), v)) for n, v in BENCHMARKS.items()},
            "gsm8k_train_tagged_only": dict(zip(("repo", "config", "split", "revision"), GSM8K_TRAIN)),
            "pending": ["IFEval subset chosen by P3", "preregistered prompt set (P3)"],
        },
        "split": {"seed": SEED, "dev_size": DEV_SIZE, "test_size": TEST_SIZE,
                  "max_eval_cluster": MAX_EVAL_CLUSTER,
                  "method": "near-dup clusters shuffled with seed; dev then test filled with clusters "
                            "<= max_eval_cluster; everything else to train"},
        "stats_definitions": {
            "input_tokens_non_padding": "sum of len(ids) from render(), incl. <|bos|>, before the shift "
                                        "(the trainer sees len(ids) - 1 inputs per conversation); no padding",
            "assistant_loss_tokens": "sum of loss_mask: assistant content + <|assistant_end|>, every assistant turn",
            "length_tokens": "distribution of len(ids) per conversation",
            "messages": "messages as stored (a system message counts as one)",
        },
        "stats": stats,
        "files": {f"{s}.jsonl": file_info(OUT_DIR / f"{s}.jsonl") for s in OUT_SPLITS}
                 | {"gsm8k_train_overlap_ids.txt": file_info(OUT_DIR / "gsm8k_train_overlap_ids.txt")},
    }
    tmp = OUT_DIR / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(OUT_DIR / "manifest.json")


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
    kept, exact = exact_dedup(splits, kept, dropped)
    near = near_dup_clusters(splits, kept)
    assign_splits(kept)
    print(f"kept {len(kept)}, dropped {sum(dropped.values())}")
    print_drops(dropped)
    print_split_summary(kept)
    tagged = Counter((r["out_split"], r["subset"]) for r in kept if r["gsm8k_train"])
    print(f"tagged GSM8K-train overlap (kept, not dropped): {sum(tagged.values())} {tagged.most_common(3)}")
    write_jsonl(splits, kept)
    write_gsm8k_tagged(kept)
    stats = split_stats(kept)
    verify_outputs(stats)
    write_manifest(splits, dropped, exact, near, stats)
    print(f"wrote {OUT_DIR}/{{train,dev,test}}.jsonl and manifest.json")


if __name__ == "__main__":
    main()
