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
    # Failure cases of the preregistered set (multi-06, nonsense-*), asked by P3 on 2026-12-12.
    "'as an AI' in the reply": ("assistant", re.compile(r"\bas an ai\b", re.I)),
    "no real-time access in the reply": ("assistant", re.compile(
        r"(don't|do not) have (real-time|real time|access to real-time)|real-time access"
        r"|access to (current|real-time) (events|information|data)", re.I)),
    "reply opens with 'I'm sorry for any confusion/inconvenience, but as an AI'": ("assistant_turn", re.compile(
        r"^I'?m sorry for (any|the) (confusion|inconvenience|misunderstanding),? but as an AI", re.I)),
    "'are you sure' / 'check again' in a later user turn": ("followup", re.compile(
        r"\bare you sure\b|please (double[- ]?)?check again", re.I)),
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
            msgs = row["messages"]
            users = [m["content"] for m in msgs if m["role"] == "user"]
            replies = [m["content"] for m in msgs if m["role"] == "assistant"]
            text = {"user": "\n".join(m["content"] for m in msgs if m["role"] in ("user", "system")),
                    "assistant": "\n".join(replies)}
            for name, (where, pattern) in PATTERNS.items():
                if where == "assistant_turn":            # anchored at the start of one reply
                    found = any(pattern.search(r) for r in replies)
                elif where == "followup":                # user turns after the first one
                    found = any(pattern.search(u) for u in users[1:])
                else:
                    found = bool(pattern.search(text[where]))
                if found:
                    hits[name][source] += 1
    print(f"{args.jsonl}: {sum(total.values())} conversations")
    for name in PATTERNS:
        c = hits[name]
        n = sum(c.values())
        print(f"{name}: {n} | without smol-contraints {n - c['smol-contraints']} | "
              + ", ".join(f"{s} {k} ({100 * k / total[s]:.1f}%)" for s, k in c.most_common(4)))


if __name__ == "__main__":
    main()
