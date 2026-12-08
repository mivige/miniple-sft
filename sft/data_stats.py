"""Per-split statistics of an SFT JSONL file, overall and per source (owner: P1).

Renders every conversation with sft/chat_template.render and prints JSON:
conversations, messages, assistant turns, conversations with a system message,
input tokens counted both as len(ids) (P1's manifest) and len(ids) - 1 (what the
trainer reads after the shift), assistant loss tokens, length distribution and
conversations per source. On data/sft/dev.jsonl it reproduces data/sft/manifest.json.

Usage:
    python -m sft.data_stats data/sft_decontam/train.jsonl
    python -m sft.data_stats data/sft_decontam/train.jsonl --exclude-source smol-contraints
"""
import argparse
import json
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from sft.chat_template import render


def one(line: str) -> tuple:
    row = json.loads(line)
    msgs = row["messages"]
    ids, mask = render(msgs)
    source = row["id"].split(":")[0]
    return (source, len(msgs), sum(m["role"] == "assistant" for m in msgs),
            int(msgs[0]["role"] == "system"), len(ids), sum(mask))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("jsonl")
    ap.add_argument("--exclude-source", default="", help="skip this source (e.g. treatment B)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    agg = defaultdict(lambda: np.zeros(5, dtype=np.int64))  # conversations, messages, turns, system, loss
    lengths = []
    with open(args.jsonl, encoding="utf-8") as f, Pool(args.workers) as pool:
        for source, n_msg, n_turn, system, n_ids, n_loss in pool.imap(one, f, chunksize=2000):
            if source == args.exclude_source:
                continue
            agg[source] += (1, n_msg, n_turn, system, n_loss)
            lengths.append(n_ids)
    L = np.array(lengths)
    tot = sum(agg.values())
    print(json.dumps({
        "file": args.jsonl, "excluded_source": args.exclude_source or None,
        "conversations": int(tot[0]), "messages": int(tot[1]), "assistant_turns": int(tot[2]),
        "with_system_message": int(tot[3]),
        "input_tokens_len_ids": int(L.sum()), "input_tokens_len_ids_minus_1": int(L.sum() - len(L)),
        "assistant_loss_tokens": int(tot[4]),
        "length_tokens": {"min": int(L.min()), "p50": int(np.percentile(L, 50)), "p90": int(np.percentile(L, 90)),
                          "p99": int(np.percentile(L, 99)), "max": int(L.max()), "mean": round(float(L.mean()), 1)},
        "by_source": {k: int(v[0]) for k, v in sorted(agg.items(), key=lambda kv: -kv[1][0])},
    }, indent=1))


if __name__ == "__main__":
    main()
