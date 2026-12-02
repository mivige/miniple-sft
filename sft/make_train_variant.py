"""Train-only data variant for an ablation (owner: P2).

Usage, from the repo root (CPU, a few minutes):
    python -m sft.make_train_variant --exclude-source smol-contraints \
        [--src data/sft] [--out <src>_no_smol-contraints]

Removes every TRAIN conversation whose source subset (the id prefix
"<subset>:orig_<split>:<row>") is excluded. dev.jsonl and test.jsonl are copied
byte for byte, so the control and the variant are evaluated on exactly the same
dev/test conversations (re-running sft/prepare_sft_data.py with
EXCLUDED_SOURCES would re-split and change them). The new manifest records the
parent manifest hash, the rule, the removed counts and the SHA256 of every file.
This is a labelled data-mixture change (docs/PROTOCOL.md).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

REPO = Path(__file__).resolve().parent.parent


def file_info(path: Path) -> dict:
    h, size, lines = hashlib.sha256(), 0, 0
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
            size += len(block)
            lines += block.count(b"\n")
    return {"sha256": h.hexdigest(), "bytes": size, "lines": lines}


def subset_of(row_id: str) -> str:
    return row_id.split(":", 1)[0]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, default=REPO / "data" / "sft")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--exclude-source", action="append", required=True,
                   help="source subset to drop from train (repeatable), e.g. smol-contraints")
    args = p.parse_args(argv)
    excluded = sorted(set(args.exclude_source))
    out = args.out or args.src.parent / (args.src.name + "_no_" + "_".join(excluded))
    if out.resolve() == args.src.resolve():
        raise SystemExit("--out must differ from --src")

    src_manifest_path = args.src / "manifest.json"
    src_manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl"):
        actual = file_info(args.src / name)["sha256"]
        if actual != src_manifest["files"][name]["sha256"]:
            raise SystemExit(f"{args.src / name} does not match its manifest; regenerate the source data")

    kept, removed = Counter(), Counter()
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "train.jsonl.tmp"
    with (args.src / "train.jsonl").open(encoding="utf-8") as fin, tmp.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            subset = subset_of(json.loads(line)["id"])
            if subset in excluded:
                removed[subset] += 1
            else:
                kept[subset] += 1
                fout.write(line)
    missing = [s for s in excluded if removed[s] == 0]
    if missing:
        tmp.unlink()
        raise SystemExit(f"no train conversation has source {missing}; sources present: {sorted(kept)}")
    tmp.replace(out / "train.jsonl")
    for name in ("dev.jsonl", "test.jsonl"):
        shutil.copyfile(args.src / name, out / name)

    manifest = {
        "created_by": "python -m sft.make_train_variant " + " ".join(f"--exclude-source {s}" for s in excluded),
        "variant": {"rule": "drop train conversations whose id prefix (source subset) is excluded; "
                            "dev/test copied unchanged",
                    "excluded_sources": excluded,
                    "train_removed_by_source": dict(removed),
                    "train_kept_by_source": dict(kept.most_common()),
                    "train_kept_total": sum(kept.values()),
                    "train_removed_total": sum(removed.values())},
        "parent": {"dir": str(args.src), "manifest_sha256": file_info(src_manifest_path)["sha256"],
                   "files": {n: src_manifest["files"][n]["sha256"] for n in ("train.jsonl", "dev.jsonl", "test.jsonl")}},
        "dataset": src_manifest.get("dataset"),
        "tokenizer": src_manifest.get("tokenizer"),
        "chat_template": src_manifest.get("chat_template"),
        "files": {n: file_info(out / n) for n in ("train.jsonl", "dev.jsonl", "test.jsonl")},
    }
    for name in ("dev.jsonl", "test.jsonl"):
        assert manifest["files"][name]["sha256"] == manifest["parent"]["files"][name]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["variant"], indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
