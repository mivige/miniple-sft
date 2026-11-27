"""Mock SFT data for developing and testing sft_train.py (owner: P2).

Usage, from the repo root (CPU + network, ~1 minute):
    python -m sft.make_mock_data [--out-dir data/sft_mock] [--n-train 160 --n-dev 40 --n-test 40]

Source: the first conversations of the original *test* split of the same pinned
public dataset P1 uses (HuggingFaceTB/smol-smoltalk @ REVISION), streamed.
Only conversations accepted by chat_template.render() and fits() are kept; about
half are multi-turn (>= 2 assistant turns) when available.
The output has the same schema as data/sft ({id, source, messages} per line)
plus a manifest.json with SHA256s, so sft_train.py treats it like the real data.
The mock is NOT decontaminated or deduplicated: never use it for results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset

from sft import chat_template
from sft.chat_template import fits, render
from sft.prepare_sft_data import DATASET, REVISION

REPO = Path(__file__).resolve().parent.parent


def file_info(path: Path) -> dict:
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
            "lines": data.count(b"\n")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, default=REPO / "data" / "sft_mock")
    p.add_argument("--n-train", type=int, default=160)
    p.add_argument("--n-dev", type=int, default=40)
    p.add_argument("--n-test", type=int, default=40)
    p.add_argument("--max-scan", type=int, default=20_000)
    args = p.parse_args()

    need = args.n_train + args.n_dev + args.n_test
    single, multi, scanned, rejected = [], [], 0, 0
    stream = load_dataset(DATASET, split="test", revision=REVISION, streaming=True)
    for idx, row in enumerate(stream):
        scanned += 1
        if len(single) >= need and len(multi) >= need // 2 or scanned > args.max_scan:
            break
        try:
            ids, _ = render(row["messages"])
        except ValueError:
            rejected += 1
            continue
        if not fits(ids):
            rejected += 1
            continue
        line = {"id": f"{row['source']}:orig_test:{idx}", "source": f"{DATASET}@{REVISION}",
                "messages": [{"role": m["role"], "content": m["content"]} for m in row["messages"]]}
        n_assistant = sum(m["role"] == "assistant" for m in row["messages"])
        (multi if n_assistant >= 2 else single).append(line)

    n_multi = min(len(multi), need // 2)
    rows = multi[:n_multi] + single[:need - n_multi]
    if len(rows) < need:
        raise SystemExit(f"only {len(rows)} usable conversations in {scanned} scanned rows")
    # Interleave deterministically so every split has single- and multi-turn rows.
    rows = rows[0::2] + rows[1::2]
    splits = {"train": rows[:args.n_train],
              "dev": rows[args.n_train:args.n_train + args.n_dev],
              "test": rows[args.n_train + args.n_dev:need]}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, items in splits.items():
        path = args.out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        rendered = [render(item["messages"]) for item in items]
        stats[name] = {
            "conversations": len(items),
            "multi_turn": sum(sum(m["role"] == "assistant" for m in i["messages"]) >= 2 for i in items),
            "input_tokens_non_padding": sum(len(ids) for ids, _ in rendered),
            "assistant_loss_tokens": sum(sum(mask) for _, mask in rendered),
        }
    manifest = {
        "created_by": "python -m sft.make_mock_data",
        "purpose": "MOCK data for trainer development/tests only; not deduplicated or decontaminated",
        "dataset": {"name": DATASET, "revision": REVISION, "split": "test (original), first rows",
                    "rows_scanned": scanned, "rows_rejected_by_template": rejected},
        "tokenizer": {"path": "baselines/validation/tokenizer.json",
                      "sha256": hashlib.sha256(chat_template.TOKENIZER_PATH.read_bytes()).hexdigest()},
        "chat_template": {"module": "sft/chat_template.py", "version": "v0",
                          "max_len_tokens": chat_template.MAX_LEN},
        "stats": stats,
        "files": {f"{s}.jsonl": file_info(args.out_dir / f"{s}.jsonl") for s in splits},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
