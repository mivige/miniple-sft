"""Candidate failure cases by fixed rules, from IFEval and the preregistered set (owner: P3, to be picked with P1).

IFEval rules (R1-R5) are mechanical filters over the per-prompt results and the generations of
runs/eval/{base50b,final_<arm>[_s1338|_s1339]}/ifeval_chat/. Candidates are listed by IFEval key,
with a short excerpt.

Preregistered-set rules (S1-S4) were added on 2026-12-12, after the blind scoring was complete. They read
the agreed per-prompt A+B+C from runs/eval/blind/scores.json and the seed-1337 replies. Every match is
listed with the replies of base (plain), control, A and B. Like R1-R5, they were written after seeing results.

    python sft/failure_candidates.py --out runs/eval/failure_candidates.md

Rules:
  R1 base never ends      base model (chat) reply hits the 1,280-token limit, while the control
                          (seed 1337) passes the prompt
  R2 loop in every seed   all 3 control seeds repeat one non-empty line >= 5 times
  R3 B drops the title    `detectable_format:title` followed by all 3 control seeds, missed by all
                          3 treatment B seeds
  R4 repeat_prompt        `combination:repeat_prompt` missed by all 3 control seeds (all of them)
  R5 SFT loses a keyword  `keywords:existence` followed by the base (chat), missed by all 3 control seeds
  S1 SFT worse than base  control A+B+C below base (plain prompt)
  S2 every arm fails      control, A and B all at A+B+C <= 2
  S3 arms disagree        control, A and B differ by >= 3 points (one seed: shows reply-level variance)
  S4 control never ends   control reply hits the 512-token limit
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sft.eval_ifeval import load_docs  # noqa: E402

EVAL = ROOT / "runs" / "eval"
SUBSET = ROOT / "sft" / "eval_sets" / "ifeval_subset.json"
SEEDS = ("", "_s1338", "_s1339")
EXCERPT = 280
PER_RULE = 4


def run(name: str) -> dict[int, dict]:
    d = EVAL / name / "ifeval_chat"
    res = {r["key"]: r for r in map(json.loads, (d / "per_prompt.jsonl").read_text(encoding="utf-8").splitlines())}
    for g in sorted(d.glob("generations.shard*.jsonl")):
        for line in g.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                res[r["key"]].update(text=r["text"], stop_reason=r["stop_reason"], new_tokens=r["new_tokens"])
    return res


def top_line(text: str) -> tuple[str, int]:
    c = Counter(l.strip() for l in text.splitlines() if l.strip())
    return c.most_common(1)[0] if c else ("", 0)


def inst(doc: dict, r: dict, iid: str) -> bool | None:
    ids = doc["instruction_id_list"]
    return r["inst_level_strict_acc"][ids.index(iid)] if iid in ids else None


def excerpt(text: str, n: int = EXCERPT) -> str:
    t = " ".join(text.split())
    return (t[:n] + " […]") if len(t) > n else t


PRESET = {"base_plain": ("Base, plain", "base50b/prompt_set_plain.jsonl"),
          "control": ("Control", "final_control/prompt_set_chat.jsonl"),
          "trtA": ("Treatment A", "final_trtA/prompt_set_chat.jsonl"),
          "trtB": ("Treatment B", "final_trtB/prompt_set_chat.jsonl")}


def preregistered(scores_path: Path) -> list[str]:
    """Markdown for the preregistered-set rules S1-S4."""
    prompts = {r["id"]: r for r in (json.loads(l) for l in (ROOT / "sft" / "eval_sets" / "prompt_set.jsonl")
                                    .read_text(encoding="utf-8").splitlines() if l.strip())}
    abc = json.loads(scores_path.read_text(encoding="utf-8"))["per_prompt_ABC"]
    gen = {lab: {r["id"]: r for r in (json.loads(l) for l in (EVAL / f).read_text(encoding="utf-8").splitlines()
                                      if l.strip())}
           for lab, (_, f) in PRESET.items()}
    arms = ("control", "trtA", "trtB")
    ids = sorted(prompts)
    rules = {
        "S1 SFT worse than base: control A+B+C below base (plain)":
            [i for i in ids if abc["control"][i] < abc["base_plain"][i]],
        "S2 every arm fails: control, A and B all at A+B+C <= 2":
            [i for i in ids if max(abc[a][i] for a in arms) <= 2],
        "S3 arms disagree by >= 3 points (seed 1337 only)":
            [i for i in ids if max(abc[a][i] for a in arms) - min(abc[a][i] for a in arms) >= 3],
        "S4 control hits the 512-token limit":
            [i for i in ids if gen["control"][i]["stop_reason"] == "max_new_tokens"],
    }
    lines = ["# Failure-case candidates (preregistered set, after the blind scoring)", "",
             "A+B+C (0-6) is the agreed score or the mean of the three scorers (`runs/eval/blind/scores.json`).", ""]
    for title, ks in rules.items():
        lines += [f"## {title}", "", f"{len(ks)} prompts: " + ", ".join(ks), ""]
        for i in ks:
            pr = prompts[i]
            turns = " / ".join(f"{m['role']}: {excerpt(m['content'], 200)}" for m in pr["messages"])
            lines += [f"### {i} ({pr['category']})", "", f"- **Conversation:** {turns}", f"- **Check:** {pr['check']}"]
            for lab, (name, _) in PRESET.items():
                r = gen[lab][i]
                n = top_line(r["text"])[1]
                loop = f"; line repeated {n}×" if n >= 5 else ""
                lines.append(f"- **{name}** (A+B+C {abc[lab][i]:.1f}; {r['stop_reason']}, {r['new_tokens']} tokens"
                             f"{loop}): {excerpt(r['text'], 400)}")
            lines.append("")
    for title, ks in rules.items():
        print(f"{len(ks):4d}  {title}")
    return lines


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=EVAL / "failure_candidates.md")
    p.add_argument("--scores", type=Path, default=EVAL / "blind" / "scores.json",
                   help="blind scores with per_prompt_ABC; the S rules are skipped if missing")
    args = p.parse_args(argv)

    docs = {d["key"]: d for d in load_docs(SUBSET)}
    base = run("base50b")
    ctl = [run("final_control" + s) for s in SEEDS]
    trb = [run("final_trtB" + s) for s in SEEDS]
    keys = sorted(docs)

    rules = {
        "R1 base never ends (base chat at the token limit, control seed 1337 passes)":
            [k for k in keys if base[k]["stop_reason"] == "max_new_tokens" and ctl[0][k]["prompt_level_strict_acc"]],
        "R2 repetition loop in all 3 control seeds":
            [k for k in keys if all(top_line(c[k]["text"])[1] >= 5 for c in ctl)],
        "R3 treatment B drops the <<title>> (all control seeds follow it, all B seeds miss it)":
            [k for k in keys if all(inst(docs[k], c[k], "detectable_format:title") for c in ctl)
             and all(inst(docs[k], b[k], "detectable_format:title") is False for b in trb)],
        "R4 repeat_prompt missed by all 3 control seeds":
            [k for k in keys if all(inst(docs[k], c[k], "combination:repeat_prompt") is False for c in ctl)],
        "R5 keyword kept by the base, lost by all 3 control seeds":
            [k for k in keys if inst(docs[k], base[k], "keywords:existence")
             and all(inst(docs[k], c[k], "keywords:existence") is False for c in ctl)],
    }
    lines = ["# Failure-case candidates (IFEval only)", "",
             "Generated by `python sft/failure_candidates.py`; rules in its docstring. Excerpts are whitespace-"
             f"collapsed and cut at {EXCERPT} characters. Control/B = seed 1337 unless noted. To be picked with P1.", ""]
    for title, ks in rules.items():
        lines += [f"## {title}", "", f"{len(ks)} prompts match; first {min(PER_RULE, len(ks))} by key: "
                  + ", ".join(map(str, ks[:PER_RULE])) + ("" if len(ks) <= PER_RULE else ", …"), ""]
        for k in ks[:PER_RULE]:
            d = docs[k]
            lines += [f"### IFEval {k}: {', '.join(d['instruction_id_list'])}", "",
                      f"- **Prompt:** {excerpt(d['prompt'], 400)}"]
            shown = [("Base chat", base[k]), ("Control", ctl[0][k])]
            if title.startswith("R3"):
                shown.append(("Treatment B", trb[0][k]))
            for name, r in shown:
                line, n = top_line(r["text"])
                loop = f"; line repeated {n}×: “{excerpt(line, 80)}”" if n >= 5 else ""
                lines.append(f"- **{name}** ({r['stop_reason']}, {r['new_tokens']} tokens, prompt "
                             f"{'pass' if r['prompt_level_strict_acc'] else 'fail'}{loop}): {excerpt(r['text'])}")
            lines.append("")
    if args.scores.exists():
        lines += preregistered(args.scores)
    else:
        print(f"{args.scores} not found: preregistered-set rules skipped")
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for title, ks in rules.items():
        print(f"{len(ks):4d}  {title}")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
