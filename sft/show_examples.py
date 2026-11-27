"""Write a few random conversations per source to a Markdown file, for reading by eye.

Usage, from the repo root:  python -m sft.show_examples
Output: data/sft_explore/examples.md (data/ is git-ignored).
"""
from collections import defaultdict
from pathlib import Path
import random

from sft.chat_template import render
from sft.explore_sft_data import DATASET, REVISION, SEED, load_sample

PER_SOURCE = 3
MAX_CHARS = 1500  # long messages are cut for reading only; the data is not modified
OUT = Path(__file__).resolve().parent.parent / "data" / "sft_explore" / "examples.md"


def main() -> None:
    sample = load_sample()
    by_source = defaultdict(list)
    for idx, src in enumerate(sample["source"]):
        by_source[src].append(idx)

    rng = random.Random(SEED)
    lines = [f"# Examples from {DATASET}@{REVISION[:8]} (sample seed {SEED})\n"]
    for src in sorted(by_source, key=lambda s: -len(by_source[s])):
        lines.append(f"\n## {src} ({len(by_source[src])} in sample)\n")
        for idx in rng.sample(by_source[src], min(PER_SOURCE, len(by_source[src]))):
            msgs = sample[idx]["messages"]
            try:
                n_tokens = f"{len(render(msgs)[0])} tokens"
            except ValueError as e:
                n_tokens = f"rejected: {e}"
            lines.append(f"\n### sample row {idx}: {len(msgs)} messages, {n_tokens}\n")
            for m in msgs:
                text = m["content"]
                if len(text) > MAX_CHARS:
                    text = text[:MAX_CHARS] + f"\n[... cut, {len(m['content'])} chars total]"
                lines.append(f"\n**{m['role']}**\n\n~~~~text\n{text}\n~~~~\n")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
