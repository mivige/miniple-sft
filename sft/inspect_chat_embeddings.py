"""Inspect the special-token embeddings (ids 32759-32767) of the base checkpoint (owner: P2).

Usage (CPU, ~1 minute; the checkpoint is a trusted instructor file):
    python -m sft.inspect_chat_embeddings [--checkpoint baselines/50b/final_l3_mix.pt] [--out FILE.json]

For the tied token embedding (= output head) and the per-layer PLE table, it
compares each special row with the distribution of the ordinary rows: L2 norm
(and its z-score / percentile), cosine similarity to the mean ordinary row,
and the distance to what an untouched initialization would look like
(N(0, 0.02): norm ~= 0.02 * sqrt(dim)). A row that never received useful
gradient during pretraining stays close to that init norm or is an outlier.
The decision on how to handle them is written in docs/SFT_TRAINER.md; with
full fine-tuning every row stays trainable.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from sft.chat_template import _load_tokenizer

REPO = Path(__file__).resolve().parent.parent
FIRST_SPECIAL, LAST_SPECIAL = 32759, 32767
INIT_STD = 0.02  # model.MiniPLE._init_weights


def row_stats(weight: torch.Tensor) -> dict:
    w = weight.float()
    norms = w.norm(dim=1)
    ordinary = torch.ones(len(w), dtype=torch.bool)
    ordinary[FIRST_SPECIAL:LAST_SPECIAL + 1] = False
    ord_norms = norms[ordinary]
    mean_row = w[ordinary].mean(0)
    sorted_norms = ord_norms.sort().values
    tok = _load_tokenizer()
    out = {
        "dim": w.shape[1],
        "init_norm_expected": INIT_STD * math.sqrt(w.shape[1]),
        "ordinary": {"mean_norm": float(ord_norms.mean()), "std_norm": float(ord_norms.std()),
                     "p01": float(ord_norms.quantile(0.01)), "p50": float(ord_norms.median()),
                     "p99": float(ord_norms.quantile(0.99)),
                     "min": float(ord_norms.min()), "max": float(ord_norms.max())},
        "special": {},
    }
    for i in range(FIRST_SPECIAL, LAST_SPECIAL + 1):
        n = norms[i]
        out["special"][i] = {
            "token": tok.id_to_token(i),
            "norm": float(n),
            "z": float((n - ord_norms.mean()) / ord_norms.std()),
            "percentile": float(torch.searchsorted(sorted_norms, n) / len(sorted_norms) * 100),
            "cos_to_mean_ordinary": float(torch.nn.functional.cosine_similarity(w[i], mean_row, dim=0)),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, default=REPO / "baselines" / "50b" / "final_l3_mix.pt")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"]
    report = {"checkpoint": str(args.checkpoint),
              "token_embedding (tied output head)": row_stats(state["token_embedding.weight"]),
              "ple_embedding (18 layers x 64)": row_stats(state["ple_embedding.weight"])}
    for table, stats in report.items():
        if table == "checkpoint":
            continue
        o = stats["ordinary"]
        print(f"\n{table}: dim {stats['dim']}, init norm ~{stats['init_norm_expected']:.3f}; ordinary rows "
              f"mean {o['mean_norm']:.3f} +- {o['std_norm']:.3f} (p1 {o['p01']:.3f}, p99 {o['p99']:.3f})")
        print(f"{'id':>6} {'token':22} {'norm':>8} {'z':>7} {'pct':>6} {'cos_mean':>9}")
        for i, s in stats["special"].items():
            print(f"{i:>6} {s['token']:22} {s['norm']:8.3f} {s['z']:7.2f} {s['percentile']:6.1f} "
                  f"{s['cos_to_mean_ordinary']:9.3f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
