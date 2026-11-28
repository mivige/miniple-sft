"""Decontamination of SFT data against the P3 evaluation sets (owner: P3, for P1/P2).

Protected texts: the frozen IFEval subset (sft/eval_sets/ifeval_subset.json) and
every message of the preregistered set (sft/eval_sets/prompt_set.jsonl).
Matching uses P1's normalization and 13-gram hashes (sft/prepare_sft_data.py):

  - IFEval prompts: 13-grams of each prompt MINUS the 13-grams of the verifier's
    own instruction descriptions (lm_eval ifeval `build_description`, with each
    prompt's kwargs and 200 seeded random instantiations per instruction type).
    smol-smoltalk's `smol-contraints` subset phrases its constraints with those same
    templates ("Your entire response should be in English, and in all lowercase
    letters..."), so template 13-grams would flag most of that subset without any
    IFEval task being present. What remains is the task content of the prompt.
  - preregistered set: all 13-grams of every message;
  - texts with fewer than 13 normalized words (no 13-gram): a message matches if its
    normalized text contains the normalized eval text as a whole-word substring.

A conversation is contaminated if any message (every role) matches.

Steps:
  1. (P3, once) build the frozen match file, needs lm_eval and datasets:
       python -m sft.eval_decontam --build
  2. (P1/P2) report or filter, needs only the match file:
       python -m sft.eval_decontam --report data/sft/dev.jsonl
       python -m sft.eval_decontam --src data/sft --out data/sft_decontam
     The second writes a train-only filtered copy; dev.jsonl/test.jsonl are copied
     byte for byte and a new manifest records the parent hashes, the match file hash
     and the removed ids (same pattern as sft/make_train_variant.py).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sft.prepare_sft_data import NGRAM, ngram_hashes, normalize  # noqa: E402

EVAL_SETS = ROOT / "sft" / "eval_sets"
MATCH_FILE = EVAL_SETS / "decontam_ngrams.json"
TEMPLATE_SEED = 0
TEMPLATE_DRAWS = 200


def file_info(path: Path) -> dict:
    h, size, lines = hashlib.sha256(), 0, 0
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
            size += len(block)
            lines += block.count(b"\n")
    return {"sha256": h.hexdigest(), "bytes": size, "lines": lines}


def build() -> dict:
    from datasets import load_dataset
    from lm_eval.tasks.ifeval import instructions_registry as registry
    from sft.eval_ifeval import DATASET, DATASET_REVISION, DEFAULT_SUBSET, HARNESS_COMMIT

    subset = json.loads(DEFAULT_SUBSET.read_text(encoding="utf-8"))
    keys = set(subset["keys"])
    full = load_dataset(DATASET, split="train", revision=DATASET_REVISION)

    template = set()
    for row in full:
        for iid, kw in zip(row["instruction_id_list"], row["kwargs"]):
            try:
                template |= ngram_hashes(registry.INSTRUCTION_DICT[iid](iid).build_description(
                    **{k: v for k, v in kw.items() if v is not None}))
            except Exception:  # some descriptions need the prompt; their random draws are below
                pass
    random.seed(TEMPLATE_SEED)
    for iid, cls in sorted(registry.INSTRUCTION_DICT.items()):
        for _ in range(TEMPLATE_DRAWS):
            try:
                template |= ngram_hashes(cls(iid).build_description())
            except Exception:
                pass

    grams: dict[int, str] = {}
    short: dict[str, str] = {}
    n_ifeval = 0
    for row in full:
        if row["key"] not in keys:
            continue
        n_ifeval += 1
        name = f"ifeval:{row['key']}"
        for g in ngram_hashes(row["prompt"]) - template:
            grams.setdefault(g, name)
        if len(normalize(row["prompt"]).split()) < NGRAM:
            short[normalize(row["prompt"])] = name
    prompt_set = EVAL_SETS / "prompt_set.jsonl"
    n_set = 0
    for line in prompt_set.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        n_set += 1
        for j, msg in enumerate(row["messages"]):
            name = f"prompt_set:{row['id']}:{j}"
            for g in ngram_hashes(msg["content"]):
                grams.setdefault(g, name)
            text = normalize(msg["content"])
            if len(text.split()) < NGRAM:
                short[text] = name
    return {
        "created_by": "python -m sft.eval_decontam --build",
        "ngram": NGRAM, "normalization": "sft.prepare_sft_data.normalize; 64-bit blake2b of 13-grams",
        "ifeval": {"dataset": DATASET, "revision": DATASET_REVISION, "subset_sha256": file_info(DEFAULT_SUBSET)["sha256"],
                   "prompts": n_ifeval, "harness_commit": HARNESS_COMMIT,
                   "template_ngrams_removed": len(template),
                   "template_source": f"build_description with each prompt's kwargs + {TEMPLATE_DRAWS} "
                                      f"random draws per instruction type (random.seed({TEMPLATE_SEED}))"},
        "prompt_set": {"file": "sft/eval_sets/prompt_set.jsonl", "sha256": file_info(prompt_set)["sha256"],
                       "prompts": n_set},
        "ngrams": {str(g): name for g, name in sorted(grams.items())},
        "short_texts": dict(sorted(short.items())),
    }


class Matcher:
    def __init__(self, match_file: Path = MATCH_FILE):
        data = json.loads(match_file.read_text(encoding="utf-8"))
        self.grams = {int(g): name for g, name in data["ngrams"].items()}
        self.short = data["short_texts"]
        self.sha256 = file_info(match_file)["sha256"]

    def hits(self, messages: list[dict]) -> list[str]:
        found = set()
        for msg in messages:
            for g in ngram_hashes(msg["content"]):
                if g in self.grams:
                    found.add(self.grams[g])
            padded = f" {normalize(msg['content'])} "
            for text, name in self.short.items():
                if f" {text} " in padded:
                    found.add(name)
        return sorted(found)


def report(path: Path, matcher: Matcher) -> dict:
    hit_rows, by_item, by_source, total = [], Counter(), Counter(), 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            total += 1
            hits = matcher.hits(row["messages"])
            if hits:
                hit_rows.append({"id": row["id"], "hits": hits})
                by_item.update(hits)
                by_source[row["id"].split(":", 1)[0]] += 1
    return {"file": str(path), "file_sha256": file_info(path)["sha256"], "match_file_sha256": matcher.sha256,
            "conversations": total, "contaminated": len(hit_rows),
            "by_source": dict(by_source.most_common()), "by_eval_item": dict(by_item.most_common()),
            "rows": hit_rows}


def make_variant(src: Path, out: Path, matcher: Matcher) -> dict:
    if out.resolve() == src.resolve():
        raise SystemExit("--out must differ from --src")
    src_manifest_path = src / "manifest.json"
    src_manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl"):
        if file_info(src / name)["sha256"] != src_manifest["files"][name]["sha256"]:
            raise SystemExit(f"{src / name} does not match its manifest; regenerate the source data")
    out.mkdir(parents=True, exist_ok=True)
    removed, removed_by_source, kept = [], Counter(), 0
    tmp = out / "train.jsonl.tmp"
    with (src / "train.jsonl").open(encoding="utf-8") as fin, tmp.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            hits = matcher.hits(row["messages"])
            if hits:
                removed.append({"id": row["id"], "hits": hits})
                removed_by_source[row["id"].split(":", 1)[0]] += 1
            else:
                kept += 1
                fout.write(line)
    tmp.replace(out / "train.jsonl")
    for name in ("dev.jsonl", "test.jsonl"):
        shutil.copyfile(src / name, out / name)
    eval_reports = {name: {k: v for k, v in report(src / name, matcher).items() if k != "rows"}
                    for name in ("dev.jsonl", "test.jsonl")}
    manifest = {
        "created_by": f"python -m sft.eval_decontam --src {src} --out {out}",
        "variant": {"rule": "drop train conversations with any message matching the P3 evaluation sets "
                            "(sft/eval_decontam.py); dev/test copied unchanged",
                    "match_file": str(MATCH_FILE.relative_to(ROOT)), "match_file_sha256": matcher.sha256,
                    "train_kept_total": kept, "train_removed_total": len(removed),
                    "train_removed_by_source": dict(removed_by_source.most_common()),
                    "train_removed": removed,
                    "dev_test_matches_not_removed": eval_reports},
        "parent": {"dir": str(src), "manifest_sha256": file_info(src_manifest_path)["sha256"],
                   "files": {n: src_manifest["files"][n]["sha256"] for n in ("train.jsonl", "dev.jsonl", "test.jsonl")}},
        "dataset": src_manifest.get("dataset"),
        "tokenizer": src_manifest.get("tokenizer"),
        "chat_template": src_manifest.get("chat_template"),
        "files": {n: file_info(out / n) for n in ("train.jsonl", "dev.jsonl", "test.jsonl")},
    }
    for name in ("dev.jsonl", "test.jsonl"):
        assert manifest["files"][name]["sha256"] == manifest["parent"]["files"][name]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true", help="(P3) write sft/eval_sets/decontam_ngrams.json")
    mode.add_argument("--report", type=Path, help="JSONL to check (prints a JSON report)")
    mode.add_argument("--src", type=Path, help="data dir to filter (train only)")
    p.add_argument("--out", type=Path, help="output data dir with --src")
    p.add_argument("--match-file", type=Path, default=MATCH_FILE)
    args = p.parse_args(argv)
    if args.build:
        data = build()
        # LF on every OS (.gitattributes eol=lf), so the SHA256 is the same on Windows and Linux.
        args.match_file.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"{args.match_file}: {len(data['ngrams'])} 13-grams, {len(data['short_texts'])} short texts, "
              f"{data['ifeval']['template_ngrams_removed']} template 13-grams excluded")
        return 0
    matcher = Matcher(args.match_file)
    if args.report:
        print(json.dumps(report(args.report, matcher), indent=2))
        return 0
    if args.out is None:
        p.error("--src requires --out")
    m = make_variant(args.src, args.out, matcher)
    print(json.dumps({k: v for k, v in m["variant"].items() if k != "train_removed"}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
