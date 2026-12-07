"""Blind scoring sheet for the preregistered prompt set (owner: P3).

Input: the frozen prompt set and one generations JSONL per model/condition, as
written by `sft/chat_generate.py --in sft/eval_sets/prompt_set.jsonl --out ...`.
Output:
    <out-dir>/sheet.csv  shuffled, anonymized rows for the scorers: item id,
                         category, check, conversation, reply, empty A/B/C/D columns
    <out-dir>/key.json   item id -> (label, prompt id), NOT to be opened by scorers
The shuffle uses a fixed seed, so the sheet is reproducible from the same inputs.
Rubric: sft/eval_sets/RUBRIC.md.

    python sft/blind_sheet.py --set sft/eval_sets/prompt_set.jsonl \\
        --gen base_plain=runs/eval/base50b/prompt_set_plain.jsonl \\
        --gen base_chat=runs/eval/base50b/prompt_set_chat.jsonl \\
        --gen sft_control=runs/eval/control/prompt_set_chat.jsonl --out-dir runs/eval/blind
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random

SEED = 20261128


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def conversation_text(messages: list[dict]) -> str:
    return "\n\n".join(f"[{m['role'].upper()}] {m['content']}" for m in messages)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", type=Path, required=True)
    p.add_argument("--gen", action="append", required=True, help="label=path/to/generations.jsonl")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)

    prompts = {r["id"]: r for r in (json.loads(l) for l in open(args.set, encoding="utf-8") if l.strip())}
    items, sources = [], {}
    for spec in args.gen:
        label, _, path = spec.partition("=")
        if not label or not path:
            p.error(f"--gen must be label=path, got {spec!r}")
        path = Path(path)
        sources[label] = {"path": str(path), "sha256": sha256_file(path)}
        rows = {r["id"]: r for r in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip())}
        if set(rows) != set(prompts):
            p.error(f"{path}: generations do not cover exactly the prompt set")
        for pid, row in rows.items():
            items.append({"label": label, "prompt_id": pid, "reply": row["text"],
                          "stop_reason": row["stop_reason"]})
    random.Random(args.seed).shuffle(items)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    key = {}
    # utf-8-sig: Excel on Windows needs the BOM to show non-ASCII text correctly.
    with open(args.out_dir / "sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "category", "check", "conversation", "reply", "A", "B", "C", "D", "notes"])
        for n, it in enumerate(items):
            item_id = f"item{n:04d}"
            pr = prompts[it["prompt_id"]]
            w.writerow([item_id, pr["category"], pr["check"], conversation_text(pr["messages"]),
                        it["reply"], "", "", "", "", ""])
            key[item_id] = {"label": it["label"], "prompt_id": it["prompt_id"],
                            "stop_reason": it["stop_reason"],
                            # lets sft/score_blind.py check that a filled sheet still has the right reply per item
                            "reply_sha256": hashlib.sha256(it["reply"].encode("utf-8")).hexdigest()}
    (args.out_dir / "key.json").write_text(json.dumps({
        "seed": args.seed, "set": str(args.set), "set_sha256": sha256_file(args.set),
        "sources": sources, "items": key}, indent=2) + "\n", encoding="utf-8")
    print(f"{len(items)} items -> {args.out_dir / 'sheet.csv'} (key in key.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
