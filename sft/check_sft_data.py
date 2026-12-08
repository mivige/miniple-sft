"""Independent check of an SFT data directory (owner: P1).

It reads only the written files and does not reuse the pipeline's dedup/split code:
  - EXACT Jaccard (not MinHash) of every dev/test conversation against ALL of train,
    on 5-word shingles of the normalized user turns, via an inverted index;
  - user side identical across splits (stricter key than the pipeline's);
  - benchmark 13-gram overlap recomputed on the written files (GSM8K train excluded);
  - structure of every dev/test row and ~5,000 random train rows: length, last role,
    number of special tokens, `source`;
  - SHA256 of every file against the directory's manifest.

Only normalize, ngram_hashes and the benchmark 13-gram sets come from
sft/prepare_sft_data.py, so that both sides protect the same benchmark texts.

Usage:  python -m sft.check_sft_data --data-dir data/sft_decontam
"""
import argparse
import hashlib
import json
import random
import zlib
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import sft.prepare_sft_data as p
from sft.chat_template import BOS_ID, fits, render

ROOT = Path(__file__).resolve().parent.parent
SHINGLE = 5


def shingles(messages: list[dict]) -> set[int]:
    """CRC32 of the 5-word shingles of each user message (a shorter message is one shingle)."""
    out = set()
    for m in messages:
        if m["role"] != "user":
            continue
        w = p.normalize(m["content"]).split()
        if len(w) < SHINGLE:
            out.add(" ".join(w) or m["content"].strip())
        else:
            out.update(" ".join(w[i:i + SHINGLE]) for i in range(len(w) - SHINGLE + 1))
    return {zlib.crc32(s.encode()) for s in out}


def user_key(messages: list[dict]) -> str:
    return hashlib.sha1("\n".join(p.normalize(m["content"]) for m in messages
                                  if m["role"] == "user").encode()).hexdigest()


# --- Parallel scan of train: state is sent once to each worker by the initializer ---
_STATE: dict = {}


def _init(eval_sizes, index, eval_keys, bench):
    _STATE.update(eval_sizes=eval_sizes, index=index, eval_keys=eval_keys, bench=bench)


def bench_names(messages: list[dict], bench: dict) -> list[str]:
    grams = set().union(*(p.ngram_hashes(m["content"]) for m in messages))
    return [name for name, b in bench.items() if name != "gsm8k_train" and not grams.isdisjoint(b)]


def _scan(lines: list[str]):
    """Best exact Jaccard per dev/test row, user-key hits and benchmark hits for a chunk of train."""
    best, key_hits, bench_hits = {}, 0, Counter()
    for line in lines:
        msgs = json.loads(line)["messages"]
        sh = shingles(msgs)
        inter = Counter(k for h in sh for k in _STATE["index"].get(h, ()))
        for k, c in inter.items():
            j = c / (len(sh) + _STATE["eval_sizes"][k] - c)
            if j > best.get(k, 0.0):
                best[k] = j
        key_hits += user_key(msgs) in _STATE["eval_keys"]
        bench_hits.update(bench_names(msgs, _STATE["bench"]))
    return best, key_hits, bench_hits, len(lines)


def chunks(path: Path, size: int = 5000):
    buf = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            buf.append(line)
            if len(buf) == size:
                yield buf
                buf = []
    if buf:
        yield buf


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sft_decontam")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    d = args.data_dir

    evals = {}
    for split in ("dev", "test"):
        with (d / f"{split}.jsonl").open(encoding="utf-8") as f:
            evals[split] = [json.loads(line) for line in f]
    eval_sh = {(s, i): shingles(r["messages"]) for s in evals for i, r in enumerate(evals[s])}
    index = defaultdict(list)
    for key, sh in eval_sh.items():
        for h in sh:
            index[h].append(key)
    eval_keys = {user_key(r["messages"]): (s, i) for s in evals for i, r in enumerate(evals[s])}
    bench = p.benchmark_ngrams()                 # loaded in the main process (see its docstring)

    best, key_hits, bench_hits, n_train = {}, 0, Counter(), 0
    init = ({k: len(v) for k, v in eval_sh.items()}, dict(index), eval_keys, bench)
    with Pool(args.workers, initializer=_init, initargs=init) as pool:
        for b, kh, bh, n in pool.imap_unordered(_scan, chunks(d / "train.jsonl")):
            for k, j in b.items():
                best[k] = max(best.get(k, 0.0), j)
            key_hits += kh
            bench_hits.update(bh)
            n_train += n

    js = [best.get(k, 0.0) for k in eval_sh]
    print(f"train rows streamed: {n_train}")
    print(f"dev/test vs train EXACT user-side Jaccard: max {max(js):.3f} | >=0.8: {sum(j >= 0.8 for j in js)} "
          f"| >=0.5: {sum(j >= 0.5 for j in js)} | >=0.3: {sum(j >= 0.3 for j in js)} (of {len(js)})")
    for j, (s, i) in sorted(((j, k) for k, j in best.items()), reverse=True)[:3]:
        u = " | ".join(m["content"] for m in evals[s][i]["messages"] if m["role"] == "user")[:160]
        print(f"   top {j:.3f} {s} {evals[s][i]['id']}: {u}".replace("\n", " "))
    print(f"train rows whose user side equals a dev/test user side: {key_hits}")
    dev_keys = {user_key(r["messages"]) for r in evals["dev"]}
    cross = sum(user_key(r["messages"]) in dev_keys for r in evals["test"])
    print(f"test rows whose user side equals a dev user side: {cross}")
    for s in evals:
        for r in evals[s]:
            bench_hits.update(f"{s}:{b}" for b in bench_names(r["messages"], bench))
    print(f"benchmark 13-gram overlap in written files: {dict(bench_hits) or 0}")

    rng = random.Random(0)                       # every dev/test row + ~5,000 random train rows
    sample = [r for s in evals for r in evals[s]]
    with (d / "train.jsonl").open(encoding="utf-8") as f:
        sample += [json.loads(line) for line in f if rng.random() < 5000 / n_train]
    bad = Counter()
    for r in sample:
        msgs = r["messages"]
        ids, _ = render(msgs)
        n_turns = sum(m["role"] in ("user", "assistant") for m in msgs)
        bad["too_long"] += not fits(ids)
        bad["ends_with_user"] += msgs[-1]["role"] != "assistant"
        bad["special_count_wrong"] += sum(t >= BOS_ID for t in ids) != 1 + 2 * n_turns
        bad["bad_source"] += r["source"] != f"{p.DATASET}@{p.REVISION}"
    print(f"structure checks on {len(sample)} rows: {dict(+bad) or 'no errors'}")

    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    hashes_ok = {name: sha256(d / name) == info["sha256"] for name, info in manifest["files"].items()}
    print(f"sha256 matches manifest: {hashes_ok}")


if __name__ == "__main__":
    main()
