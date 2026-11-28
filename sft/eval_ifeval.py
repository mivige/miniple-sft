"""IFEval on a frozen subset with the official verifier (owner: P3).

Pipeline (one command per checkpoint and prompting condition):
    1. prompts: google/IFEval at a pinned revision, restricted to the frozen
       subset of keys in --subset (see sft/make_ifeval_subset.py); each prompt is
       one user message rendered by sft.chat_template.render_prompt() ("chat") or
       by the plain-text format of sft.chat_generate ("plain", base model only);
    2. generation: sft.chat_generate.ChatGenerator, greedy, FP32, stop at
       <|assistant_end|> / <|bos|> (plain: also "\\nUser:"), max_new_tokens 1280
       (the harness's ifeval.yaml max_gen_toks). --workers N runs N processes on the
       same GPU, each on every N-th prompt (decoding is per prompt, so the split does
       not change any output). Generations are appended and resumed by key;
    3. scoring: lm_eval.tasks.ifeval.utils.process_results from lm-evaluation-harness
       at the pinned commit (requirements-eval.txt), on response = generated text with
       leading/trailing whitespace stripped. Reported separately: prompt-level and
       instruction-level accuracy, strict and loose.

Example:
    python sft/eval_ifeval.py --checkpoint baselines/50b/final_l3_mix.pt --condition plain \\
        --out-dir runs/eval/base50b/ifeval_plain --workers 4
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATASET = "google/IFEval"
DATASET_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
HARNESS_COMMIT = "d6de81643928d653435c431bae19945d41d32520"
DEFAULT_SUBSET = ROOT / "sft" / "eval_sets" / "ifeval_subset.json"
MAX_NEW_TOKENS = 1280


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def load_docs(subset_path: Path) -> list[dict]:
    from datasets import load_dataset
    subset = json.loads(subset_path.read_text(encoding="utf-8"))
    if subset["dataset"] != DATASET or subset["revision"] != DATASET_REVISION:
        raise ValueError("subset file was built for a different dataset/revision")
    keys = set(subset["keys"])
    ds = load_dataset(DATASET, split="train", revision=DATASET_REVISION)
    docs = [dict(r) for r in ds if r["key"] in keys]
    if len(docs) != len(keys):
        raise ValueError(f"subset has {len(keys)} keys but {len(docs)} were found in the dataset")
    return sorted(docs, key=lambda r: r["key"])


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.add(json.loads(line)["key"])
    return out


def run_shard(args, docs: list[dict], shard: int, num_shards: int) -> None:
    import torch
    from sft import chat_generate as G

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    path = args.out_dir / f"generations.shard{shard}of{num_shards}.jsonl"
    seen = done_keys(path)
    todo = [d for i, d in enumerate(docs) if i % num_shards == shard and d["key"] not in seen]
    if not todo:
        return
    model = G.load_model(args.checkpoint, device)
    gen = G.ChatGenerator(model, device, args.dtype, temperature=0.0)
    with open(path, "a", encoding="utf-8") as f:
        for n, doc in enumerate(todo):
            t0 = time.perf_counter()
            res = G.generate_reply(gen, [{"role": "user", "content": doc["prompt"]}], args.condition,
                                   args.max_new_tokens)
            res["seconds"] = time.perf_counter() - t0
            f.write(json.dumps({"key": doc["key"], **res}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[shard {shard}] {n + 1}/{len(todo)} key={doc['key']} {res['stop_reason']} "
                  f"{res['new_tokens']} tok {res['seconds']:.1f}s", flush=True)


def score(docs: list[dict], generations: dict) -> dict:
    from lm_eval.tasks.ifeval.utils import process_results

    prompt = defaultdict(list)
    inst = defaultdict(list)
    by_type = defaultdict(lambda: [0, 0])
    per_prompt = []
    for doc in docs:
        response = generations[doc["key"]]["text"].strip()
        r = process_results(doc, [response])
        for k in ("prompt_level_strict_acc", "prompt_level_loose_acc"):
            prompt[k].append(bool(r[k]))
        for k in ("inst_level_strict_acc", "inst_level_loose_acc"):
            inst[k].extend(bool(x) for x in r[k])
        for iid, ok in zip(doc["instruction_id_list"], r["inst_level_strict_acc"]):
            by_type[iid][0] += bool(ok)
            by_type[iid][1] += 1
        per_prompt.append({"key": doc["key"], **{k: r[k] for k in r}})
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    return {
        "prompts": len(docs),
        "instructions": len(inst["inst_level_strict_acc"]),
        "prompt_level_strict_acc": mean(prompt["prompt_level_strict_acc"]),
        "inst_level_strict_acc": mean(inst["inst_level_strict_acc"]),
        "prompt_level_loose_acc": mean(prompt["prompt_level_loose_acc"]),
        "inst_level_loose_acc": mean(inst["inst_level_loose_acc"]),
        "inst_level_strict_acc_by_type": {k: {"followed": v[0], "total": v[1], "acc": v[0] / v[1]}
                                          for k, v in sorted(by_type.items())},
    }, per_prompt


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--condition", choices=("chat", "plain"), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--subset", type=Path, default=DEFAULT_SUBSET)
    p.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    p.add_argument("--workers", type=int, default=1, help="processes on the same GPU")
    p.add_argument("--shard", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--num-shards", type=int, default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    docs = load_docs(args.subset)

    if args.shard is not None:  # worker process
        run_shard(args, docs, args.shard, args.num_shards)
        return 0

    settings_path = args.out_dir / "settings.json"
    settings = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
                "condition": args.condition, "dataset": DATASET, "dataset_revision": DATASET_REVISION,
                "subset": str(args.subset), "subset_sha256": sha256_file(args.subset),
                "harness_commit": HARNESS_COMMIT, "max_new_tokens": args.max_new_tokens,
                "dtype": args.dtype, "decoding": "greedy", "kv_cache": "sdpa",
                "generator_sha256": sha256_file(ROOT / "sft" / "chat_generate.py"),
                "chat_template_sha256": sha256_file(ROOT / "sft" / "chat_template.py"),
                "ifeval_script_sha256": sha256_file(Path(__file__)),
                "response_postprocessing": "strip leading/trailing whitespace"}
    if settings_path.exists():
        old = json.loads(settings_path.read_text(encoding="utf-8"))
        changed = {k for k in settings if old.get(k) != settings[k]}
        if changed:
            raise ValueError(f"{args.out_dir} holds generations made with different settings: "
                             f"{sorted(changed)}. Use a new --out-dir.")
    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    if args.workers == 1:
        run_shard(args, docs, 0, 1)
    else:
        base = [sys.executable, "-u", str(Path(__file__)), "--checkpoint", str(args.checkpoint),
                "--condition", args.condition, "--out-dir", str(args.out_dir), "--subset", str(args.subset),
                "--max-new-tokens", str(args.max_new_tokens), "--dtype", args.dtype,
                "--num-shards", str(args.workers)]
        procs = [subprocess.Popen(base + ["--shard", str(i)]) for i in range(args.workers)]
        codes = [proc.wait() for proc in procs]
        if any(codes):
            raise RuntimeError(f"worker exit codes {codes}; rerun the same command to resume")
    wall = time.perf_counter() - t0

    generations = {}
    for path in sorted(args.out_dir.glob("generations.shard*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    generations[row["key"]] = row
    missing = [d["key"] for d in docs if d["key"] not in generations]
    if missing:
        raise RuntimeError(f"{len(missing)} prompts have no generation; rerun to resume")
    result, per_prompt = score(docs, generations)
    stops = defaultdict(int)
    for d in docs:
        stops[generations[d["key"]]["stop_reason"]] += 1
    result.update({"settings": settings, "stop_reasons": dict(stops),
                   "generated_tokens": sum(generations[d["key"]]["new_tokens"] for d in docs),
                   "generation_seconds_sum": sum(generations[d["key"]]["seconds"] for d in docs),
                   "wall_seconds_this_invocation": wall, "workers": args.workers})
    (args.out_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with open(args.out_dir / "per_prompt.jsonl", "w", encoding="utf-8") as f:
        for row in per_prompt:
            f.write(json.dumps(row) + "\n")
    print(json.dumps({k: result[k] for k in ("prompts", "instructions", "prompt_level_strict_acc",
                                             "inst_level_strict_acc", "prompt_level_loose_acc",
                                             "inst_level_loose_acc", "stop_reasons")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
