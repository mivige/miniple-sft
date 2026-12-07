"""How much of an IFEval score comes from copying the prompt (owner: P3). CPU only.

The base model often starts its reply by repeating the user's request. Two measurements:
  1. echo baseline: the official verifier applied to the prompt text itself, used as the reply.
     An instruction this passes can be satisfied by a reply that only copies the prompt; for
     example, the prompt already contains the <<title>> or the required keywords;
  2. echo rate per evaluated run: share of replies whose first 40 words contain 8 consecutive
     words of the prompt's start (the first prompt word may be dropped). Among the passed
     instructions, count those that the prompt itself also passes and whose reply echoes the
     prompt ("pass explained by the echo").

Measurement 2 is descriptive. It shows that the copied prompt is enough to pass, not that the
model passed because of it.

    python sft/ifeval_echo.py --runs base50b/ifeval_chat base50b/ifeval_plain final_control/ifeval_chat \\
        --out runs/eval/ifeval_echo.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sft.eval_ifeval import load_docs, score  # noqa: E402

SUBSET = ROOT / "sft" / "eval_sets" / "ifeval_subset.json"
ECHO_WORDS, ECHO_WINDOW = 8, 40


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def echoes(prompt: str, reply: str) -> bool:
    p, r = words(prompt), words(reply)[:ECHO_WINDOW]
    for start in (0, 1):
        seq = p[start:start + ECHO_WORDS]
        if len(seq) == ECHO_WORDS and any(r[i:i + ECHO_WORDS] == seq for i in range(len(r) - ECHO_WORDS + 1)):
            return True
    return False


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="dirs under runs/eval with per_prompt.jsonl + generations")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    docs = load_docs(SUBSET)
    by_key = {d["key"]: d for d in docs}
    base_res, base_pp = score(docs, {d["key"]: {"text": d["prompt"]} for d in docs})
    prompt_passes = {r["key"]: dict(zip(by_key[r["key"]]["instruction_id_list"], r["inst_level_strict_acc"]))
                     for r in base_pp}
    out = {"echo_rule": f"first {ECHO_WINDOW} reply words contain {ECHO_WORDS} consecutive prompt-start words",
           "prompt_as_reply": {k: base_res[k] for k in ("prompt_level_strict_acc", "inst_level_strict_acc")},
           "prompt_as_reply_by_type": {k: v["acc"] for k, v in base_res["inst_level_strict_acc_by_type"].items()
                                       if v["acc"] > 0},
           "runs": {}}
    for name in args.runs:
        d = ROOT / "runs" / "eval" / name
        res = {r["key"]: r for r in map(json.loads, (d / "per_prompt.jsonl").read_text(encoding="utf-8").splitlines())}
        for g in sorted(d.glob("generations.shard*.jsonl")):
            for line in g.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    res[r["key"]]["text"] = r["text"]
        echo = {k for k, r in res.items() if echoes(by_key[k]["prompt"], r["text"])}
        passed = explained = 0
        explained_types = Counter()
        for k, r in res.items():
            for iid, ok in zip(by_key[k]["instruction_id_list"], r["inst_level_strict_acc"]):
                if ok:
                    passed += 1
                    if k in echo and prompt_passes[k][iid]:
                        explained += 1
                        explained_types[iid] += 1
        prompt_ok = [k for k, r in res.items() if r["prompt_level_strict_acc"]]
        out["runs"][name] = {
            "replies": len(res), "echo_replies": len(echo),
            "prompt_level_passes": len(prompt_ok),
            "prompt_level_passes_with_echo": sum(k in echo for k in prompt_ok),
            "prompt_level_passes_with_echo_and_prompt_alone_passes": sum(
                k in echo and all(prompt_passes[k].values()) for k in prompt_ok),
            "instructions_passed": passed, "instructions_passed_explained_by_echo": explained,
            "explained_by_type": dict(explained_types.most_common()),
        }
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    pa = out["prompt_as_reply"]
    print(f"prompt as reply: prompt strict {pa['prompt_level_strict_acc']:.2%}, inst strict {pa['inst_level_strict_acc']:.2%}")
    for name, r in out["runs"].items():
        print(f"{name}: echo {r['echo_replies']}/{r['replies']}; prompt passes {r['prompt_level_passes']}, "
              f"with echo {r['prompt_level_passes_with_echo']}, with echo and the prompt alone passing "
              f"{r['prompt_level_passes_with_echo_and_prompt_alone_passes']}; instructions passed {r['instructions_passed']}, "
              f"explained by the echo {r['instructions_passed_explained_by_echo']}")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
