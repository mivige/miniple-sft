"""Full P3 evaluation of one checkpoint with one command, JSON output (owner: P3).

Runs, in this order, each as its own process with the frozen settings of the P3 scripts:
  1. loss        held-out assistant-token loss on <data-dir>/<split>.jsonl, FP32 (sft/eval_assistant_loss.py)
  2. prompt_set  preregistered set, greedy, max_new_tokens 512 (sft/chat_generate.py), per condition
  3. ifeval      frozen IFEval subset, greedy, max_new_tokens 1280 (sft/eval_ifeval.py), per condition
  4. frozen_ce   frozen 128 x 2048 validation CE, batch 4 (scripts/evaluate_loss.py)
  5. retention   HellaSwag, PIQA, ARC-E, ARC-C, full sets, batch 16 (scripts/evaluate.py)
then writes <out-dir>/summary.json with the headline numbers, their source files and the code state.

A step whose output already exists is not run again (the runs are deterministic and IFEval
resumes by key), so an interrupted evaluation is resumed by repeating the same command.
The checkpoint SHA256 is checked against --expected-sha256 before anything runs.

Protocol: --split dev for every checkpoint; --split test only for the final checkpoints
(the split only changes the loss step; IFEval, prompt set and retention do not depend on it).

    python sft/eval_checkpoint.py --checkpoint runs/sft/control/final.pt \\
        --expected-sha256 <sha256 from P2> --out-dir runs/eval/control --split dev
    # base model, both prompting conditions:
    python sft/eval_checkpoint.py --checkpoint baselines/50b/final_l3_mix.pt \\
        --out-dir runs/eval/base50b --conditions plain chat
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROMPT_SET = ROOT / "sft" / "eval_sets" / "prompt_set.jsonl"
PROMPT_SET_MAX_NEW_TOKENS = 512  # sft/eval_sets/RUBRIC.md
RETENTION_METRICS = {"hellaswag": "acc_norm,none", "piqa": "acc,none",
                     "arc_easy": "acc,none", "arc_challenge": "acc_norm,none"}
STEPS = ("loss", "prompt_set", "ifeval", "frozen_ce", "retention")
LOOP_MIN_REPEATS = 5  # diagnostic only: a reply "loops" if one non-empty line occurs >= 5 times


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"),
            "dirty_files": [l for l in run("status", "--porcelain", "--", "sft", "scripts", "model.py",
                                           "tokenizer_utils.py").splitlines() if l]}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def reply_stats(rows: list[dict]) -> dict:
    """Stop reasons, reply lengths and repetition loops of a list of generations."""
    def loops(text: str) -> bool:
        c = Counter(l.strip() for l in text.splitlines() if l.strip())
        return bool(c) and c.most_common(1)[0][1] >= LOOP_MIN_REPEATS
    lengths = [r["new_tokens"] for r in rows]
    return {"replies": len(rows),
            "stop_reasons": dict(Counter(r["stop_reason"] for r in rows).most_common()),
            "new_tokens_median": statistics.median(lengths) if lengths else None,
            "new_tokens_mean": statistics.fmean(lengths) if lengths else None,
            "replies_with_line_repeated_5x": sum(loops(r["text"]) for r in rows)}


def run_step(name: str, cmd: list[str], log: Path, done: Path) -> dict:
    if done.exists():
        print(f"[{name}] skip, {done} exists", flush=True)
        return {"status": "existing", "output": str(done)}
    print(f"[{name}] {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with log.open("w", encoding="utf-8") as f:
        code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    status = "ok" if code == 0 and done.exists() else f"failed (exit {code}, see {log})"
    print(f"[{name}] {status}, {time.time() - t0:.0f} s", flush=True)
    return {"status": status, "output": str(done), "seconds": time.time() - t0, "command": cmd}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--expected-sha256", default=None, help="fail unless the checkpoint has this SHA256")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sft",
                   help="SFT data dir with <split>.jsonl and manifest.json")
    p.add_argument("--conditions", nargs="+", choices=("chat", "plain"), default=["chat"],
                   help="prompting conditions for IFEval and the prompt set (plain: base model only)")
    p.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    p.add_argument("--workers", type=int, default=6, help="IFEval processes on the same GPU")
    args = p.parse_args(argv)

    ckpt_sha = sha256_file(args.checkpoint)
    if args.expected_sha256 and ckpt_sha != args.expected_sha256.lower():
        raise SystemExit(f"{args.checkpoint}: SHA256 {ckpt_sha} != expected {args.expected_sha256}")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    py, ck = sys.executable, str(args.checkpoint)
    steps: dict[str, dict] = {}

    if "loss" in args.steps:
        f = out / f"{args.split}_loss.json"
        steps["loss"] = run_step("loss", [py, "-u", "sft/eval_assistant_loss.py", "--checkpoint", ck,
                                          "--data", str(args.data_dir / f"{args.split}.jsonl"),
                                          "--manifest", str(args.data_dir / "manifest.json"),
                                          "--expected-sha256", ckpt_sha, "--dtype", "fp32", "--out", str(f),
                                          "--per-conversation-out", str(out / f"{args.split}_loss_per_conv.jsonl")],
                                 out / f"{args.split}_loss.log", f)
    for cond in args.conditions:
        if "prompt_set" in args.steps:
            f = out / f"prompt_set_{cond}.jsonl"
            steps[f"prompt_set_{cond}"] = run_step(
                f"prompt_set_{cond}", [py, "-u", "sft/chat_generate.py", "--checkpoint", ck, "--in", str(PROMPT_SET),
                                       "--out", str(f), "--condition", cond,
                                       "--max-new-tokens", str(PROMPT_SET_MAX_NEW_TOKENS)],
                out / f"prompt_set_{cond}.log", f)
        if "ifeval" in args.steps:
            d = out / f"ifeval_{cond}"
            steps[f"ifeval_{cond}"] = run_step(
                f"ifeval_{cond}", [py, "-u", "sft/eval_ifeval.py", "--checkpoint", ck, "--condition", cond,
                                   "--out-dir", str(d), "--workers", str(args.workers)],
                out / f"ifeval_{cond}.log", d / "results.json")
    if "frozen_ce" in args.steps:
        f = out / "frozen_ce.json"
        steps["frozen_ce"] = run_step("frozen_ce", [py, "-u", "scripts/evaluate_loss.py", "--checkpoint", ck,
                                                    "--out", str(f), "--batch-size", "4"], out / "frozen_ce.log", f)
    if "retention" in args.steps:
        f = out / "retention.json"
        steps["retention"] = run_step("retention", [py, "-u", "scripts/evaluate.py", "--checkpoint", ck,
                                                    "--data-dir", "baselines/validation", "--out", str(f),
                                                    "--batch-size", "16"], out / "retention.log", f)

    # Summary of whatever outputs exist in out-dir (also from earlier invocations).
    prev = out / "summary.json"
    if prev.exists():
        old = json.loads(prev.read_text(encoding="utf-8"))
        if old.get("checkpoint_sha256") == ckpt_sha:  # keep the commands of earlier invocations
            steps = {**old.get("steps", {}),
                     **{k: v for k, v in steps.items() if v["status"] != "existing" or k not in old.get("steps", {})}}
    s: dict = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": ckpt_sha, "split": args.split,
               "created_by": "python sft/eval_checkpoint.py " + " ".join(argv if argv is not None else sys.argv[1:]),
               "git": git_state(), "steps": steps, "results": {}}
    res = s["results"]
    for split in ("dev", "test"):
        f = out / f"{split}_loss.json"
        if f.exists():
            r = json.loads(f.read_text(encoding="utf-8"))
            if r["checkpoint_sha256"] == ckpt_sha:
                res[f"{split}_assistant_token_loss"] = {
                    **{k: r.get(k) for k in ("assistant_token_loss", "loss_tokens", "conversations", "dtype")},
                    "data_sha256": r["data_info"]["data_sha256"]}
    for cond in ("plain", "chat"):
        f = out / f"ifeval_{cond}" / "results.json"
        if f.exists():
            r = json.loads(f.read_text(encoding="utf-8"))
            if r["settings"]["checkpoint_sha256"] == ckpt_sha:
                gens = [g for g in sorted((out / f"ifeval_{cond}").glob("generations.shard*.jsonl"))
                        for g in read_jsonl(g)]
                res[f"ifeval_{cond}"] = {**{k: r[k] for k in (
                    "prompts", "instructions", "prompt_level_strict_acc", "inst_level_strict_acc",
                    "prompt_level_loose_acc", "inst_level_loose_acc")}, **reply_stats(gens)}
        f = out / f"prompt_set_{cond}.jsonl"
        meta = f.with_suffix(".settings.json")
        if f.exists() and meta.exists() and json.loads(meta.read_text(encoding="utf-8")).get("checkpoint_sha256") == ckpt_sha:
            res[f"prompt_set_{cond}"] = {"file": str(f), "scored": False,
                                         "note": "scored blind with sft/blind_sheet.py", **reply_stats(read_jsonl(f))}
    f = out / "frozen_ce.json"
    if f.exists():
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["checkpoint_sha256"] == ckpt_sha:
            res["frozen_ce"] = {k: r[k] for k in ("loss", "dtype", "attention_backend", "loss_backend", "batch_size")}
    f = out / "retention.json"
    if f.exists():
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["checkpoint_sha256"] == ckpt_sha:
            res["retention"] = {t: {"metric": m.split(",")[0], "value": r["results"][t][m],
                                    "stderr": r["results"][t][m.replace(",", "_stderr,")]}
                                for t, m in RETENTION_METRICS.items()}
    (out / "summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    failed = [k for k, v in steps.items() if v["status"].startswith("failed")]
    if failed:
        print(f"failed steps: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
