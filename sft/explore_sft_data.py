"""Exploration of a random sample of the SFT dataset (no files written).

Usage, from the repo root:  python -m sft.explore_sft_data
Numbers are estimates on a sample; official counts come from prepare_sft_data.py.
"""
from collections import Counter, defaultdict
import re

from datasets import load_dataset
import numpy as np

from sft.chat_template import MAX_LEN, render

DATASET = "HuggingFaceTB/smol-smoltalk"
REVISION = "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"
SEED = 1337
SAMPLE = 10_000


def load_sample():
    """The pinned dataset, shuffled with SEED, first SAMPLE rows."""
    ds = load_dataset(DATASET, split="train", revision=REVISION)
    return ds.shuffle(seed=SEED).select(range(SAMPLE))


def main() -> None:
    sample = load_sample()

    errors = Counter()                  # why render() rejected a conversation
    lengths = defaultdict(list)         # source -> len(ids) of valid conversations
    loss_tokens = defaultdict(list)     # source -> sum(mask)
    total, has_system = Counter(), Counter()   # per source, over all sampled rows
    for row in sample:
        msgs, src = row["messages"], row["source"]
        total[src] += 1
        has_system[src] += msgs[0]["role"] == "system"
        try:
            ids, mask = render(msgs)
        except ValueError as e:
            errors[re.sub(r"\d+", "N", str(e))] += 1   # group "message 3: ..." with "message 5: ..."
            continue
        lengths[src].append(len(ids))
        loss_tokens[src].append(sum(mask))

    n_ok = sum(len(v) for v in lengths.values())
    print(f"{DATASET}@{REVISION[:8]}  sample={SAMPLE} seed={SEED}")
    print(f"valid: {n_ok}  rejected by render: {SAMPLE - n_ok}")
    for reason, n in errors.most_common():
        print(f"   {n:>5}  {reason}")

    all_len = np.concatenate([np.array(v) for v in lengths.values()])
    all_loss = np.concatenate([np.array(v) for v in loss_tokens.values()])
    print(f"\nlen(ids) percentiles 50/90/99/max: {np.percentile(all_len, [50, 90, 99]).astype(int)} {all_len.max()}")
    print(f"> {MAX_LEN} tokens: {(all_len > MAX_LEN).sum()} ({100 * (all_len > MAX_LEN).mean():.1f}%)")
    print(f"loss tokens / input tokens: {all_loss.sum() / all_len.sum():.2f}")

    print(f"\n{'source':28} {'n':>5} {'valid':>6} {'system%':>8} {'med len':>8} {'>2048%':>7} {'med loss':>9}")
    for src in sorted(total, key=lambda s: -total[s]):
        L, M = np.array(lengths[src]), np.array(loss_tokens[src])
        if len(L) == 0:
            print(f"{src:28} {total[src]:>5} {0:>6}  (all rejected)")
            continue
        print(f"{src:28} {total[src]:>5} {len(L):>6} {100 * has_system[src] / total[src]:>7.1f}% "
              f"{int(np.median(L)):>8} {100 * (L > MAX_LEN).mean():>6.1f}% {int(np.median(M)):>9}")


if __name__ == "__main__":
    main()
