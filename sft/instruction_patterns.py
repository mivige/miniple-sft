"""Train conversations that ask for some IFEval instruction types, per source (owner: P1).

Each pattern is a regular expression on the wording of an IFEval instruction, searched
in the user + system text (or in the reply text, where marked). Counts are lower bounds:
rephrased requests are missed. Used for docs/REPORT_P1_data.md, section 7.

Usage:  python -m sft.instruction_patterns data/sft_decontam/train.jsonl
"""
import argparse
import json
import re
from collections import Counter, defaultdict

PATTERNS = {   # name: (where, regex)
    "title asked (detectable_format:title)":
        ("user", re.compile(r"double angular brackets|<<[^<>\n]{1,80}>>", re.I)),
    "title given in the reply": ("assistant", re.compile(r"<<[^<>\n]{1,80}>>")),
    "placeholders asked (detectable_content:number_placeholders)":
        ("user", re.compile(r"placeholders? (represented|such as|like)|square brackets", re.I)),
    "yes/no answer asked (detectable_format:constrained_response)":
        ("user", re.compile(r"my answer is (yes|no)", re.I)),
    "repeat the request asked (combination:repeat_prompt)":
        ("user", re.compile(r"repeat (the|this) (request|question|prompt)|first repeat", re.I)),
    "[Your Name] in the reply": ("assistant", re.compile(r"\[Your Name\]", re.I)),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("jsonl")
    args = ap.parse_args()

    hits, total = defaultdict(Counter), Counter()
    with open(args.jsonl, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            source = row["id"].split(":")[0]
            total[source] += 1
            text = {"user": "\n".join(m["content"] for m in row["messages"] if m["role"] in ("user", "system")),
                    "assistant": "\n".join(m["content"] for m in row["messages"] if m["role"] == "assistant")}
            for name, (where, pattern) in PATTERNS.items():
                if pattern.search(text[where]):
                    hits[name][source] += 1
    print(f"{args.jsonl}: {sum(total.values())} conversations")
    for name in PATTERNS:
        c = hits[name]
        n = sum(c.values())
        print(f"{name}: {n} | without smol-contraints {n - c['smol-contraints']} | "
              + ", ".join(f"{s} {k} ({100 * k / total[s]:.1f}%)" for s, k in c.most_common(4)))


if __name__ == "__main__":
    main()
