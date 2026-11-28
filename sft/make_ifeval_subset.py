"""Build the frozen IFEval subset file (owner: P3).

The subset is defined by rules on the instructions only, written down before
any model output is looked at: drop every prompt that contains one of the
--exclude instruction ids, and (with --max-feasible-words) every prompt that asks
for "at least N" words with N above the number of words that fit in the
generation budget. The output lists the kept keys, the rule, the pinned
dataset revision and counts, and is committed with its SHA256 (docs/P3_decisions.md).

    python sft/make_ifeval_subset.py --exclude language:response_language --max-feasible-words 972
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sft.eval_ifeval import DATASET, DATASET_REVISION, DEFAULT_SUBSET  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exclude", nargs="+", required=True, help="instruction ids to exclude")
    p.add_argument("--max-feasible-words", type=int, default=None,
                   help="drop prompts requiring 'at least N' words with N above this")
    p.add_argument("--reason", default="", help="why these prompts are excluded")
    p.add_argument("--out", type=Path, default=DEFAULT_SUBSET)
    args = p.parse_args(argv)
    from datasets import load_dataset
    ds = load_dataset(DATASET, split="train", revision=DATASET_REVISION)
    known = {i for r in ds for i in r["instruction_id_list"]}
    unknown = set(args.exclude) - known
    if unknown:
        p.error(f"unknown instruction ids: {sorted(unknown)}")
    def too_long(r) -> bool:
        if args.max_feasible_words is None:
            return False
        return any(i == "length_constraints:number_words" and kw["relation"] == "at least"
                   and kw["num_words"] > args.max_feasible_words
                   for i, kw in zip(r["instruction_id_list"], r["kwargs"]))

    dropped_type = [r["key"] for r in ds if set(r["instruction_id_list"]) & set(args.exclude)]
    dropped_len = [r["key"] for r in ds if too_long(r) and r["key"] not in set(dropped_type)]
    kept = [r for r in ds if r["key"] not in set(dropped_type) | set(dropped_len)]
    out = {
        "dataset": DATASET, "revision": DATASET_REVISION, "split": "train",
        "rule": ("drop every prompt containing at least one excluded instruction id; "
                 "drop every prompt requiring 'at least N' words with N > max_feasible_words"),
        "excluded_instruction_ids": sorted(args.exclude), "max_feasible_words": args.max_feasible_words,
        "reason": args.reason,
        "dropped_keys_by_instruction_type": sorted(dropped_type),
        "dropped_keys_by_length": sorted(dropped_len),
        "prompts_total": len(ds), "prompts_kept": len(kept),
        "instructions_kept": sum(len(r["instruction_id_list"]) for r in kept),
        "instruction_counts_kept": dict(sorted(Counter(i for r in kept for i in r["instruction_id_list"]).items())),
        "keys": sorted(r["key"] for r in kept),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # LF on every OS (.gitattributes eol=lf), so the SHA256 is the same on Windows and Linux.
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{args.out}: {len(kept)}/{len(ds)} prompts, {out['instructions_kept']} instructions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
