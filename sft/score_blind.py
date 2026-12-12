"""Scores of the preregistered prompt set from the filled blind sheets (owner: P3).

Input: key.json written by sft/blind_sheet.py and one filled sheet per scorer (columns A, B, C in
{0, 1, 2}, D in {0, 1}). Rubric: sft/eval_sets/RUBRIC.md. The scorers' sheets are either:
- each a filled copy of sheet.csv, or
- when the key has an assignment (blind_sheet.py --scorers), each that scorer's sheet_<name>.csv,
  and the name in --sheet must match.

Every item must have at least two scores.

    python sft/score_blind.py --key runs/eval/blind/key.json \\
        --sheet s1=runs/eval/blind/sheet_s1.csv --sheet s2=runs/eval/blind/sheet_s2.csv \\
        [--resolved runs/eval/blind/resolved.csv] --out runs/eval/blind/scores.json

Steps, as the rubric prescribes:
  1. checks: every sheet has exactly the items it was given, the same reply text (SHA256 in
     the key), and valid scores;
  2. agreement between scorers, per criterion: exact agreement and quadratic-weighted
     Cohen's kappa, per pair of scorers on the items they share, plus the mean over pairs;
  3. a 2-point disagreement on A, B or C is discussed. The script lists these in to_discuss.csv
     and stops, unless --resolved gives the agreed score (columns item, criterion, score).
     Every other score is the mean over the scorers of that item;
  4. per model/condition label:
     - mean A+B+C overall and per category, with the standard error over the 60 prompts;
     - share of replies with A = 2;
     - share with D = 1.
     A share is the mean over scorers of the indicator. An agreed score counts for every scorer.

--compare a:b adds a paired sign-flip permutation test on the per-prompt A+B+C. These tests are
exploratory: the rubric fixes only the summary numbers above.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys

CRITERIA = {"A": (0, 1, 2), "B": (0, 1, 2), "C": (0, 1, 2), "D": (0, 1)}
DISCUSS = ("A", "B", "C")  # rubric: 2-point disagreements on these are discussed
PERMUTATIONS = 100_000
PERM_SEED = 20261207


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_sheet(path: Path, key: dict, name: str) -> dict[str, dict[str, int]]:
    """item -> {criterion: score}; raises ValueError on any mismatch with the key or invalid score."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    items = key["items"]
    if "assignment" in key:
        if name not in key["assignment"]:
            raise ValueError(f"{name}: not a scorer of this key (scorers: {sorted(key['assignment'])})")
        expected = set(key["assignment"][name])
    else:
        expected = set(items)
    seen = [r["item"] for r in rows]
    if len(seen) != len(set(seen)):
        raise ValueError(f"{name}: duplicated item ids")
    if set(seen) != expected:
        missing, extra = sorted(expected - set(seen)), sorted(set(seen) - expected)
        raise ValueError(f"{name}: items differ from the ones assigned (missing {missing[:5]}, extra {extra[:5]})")
    out, errors = {}, []
    for r in rows:
        k = items[r["item"]]
        if "reply_sha256" in k and sha256_text(r["reply"]) != k["reply_sha256"]:
            errors.append(f"{r['item']}: reply text changed or rows misaligned")
            continue
        scores = {}
        for c, allowed in CRITERIA.items():
            v = (r.get(c) or "").strip()
            try:
                s = int(float(v)) if v and float(v).is_integer() else None
            except ValueError:
                s = None
            if s not in allowed:
                errors.append(f"{r['item']}: {c}={v!r} not in {allowed}")
            scores[c] = s
        out[r["item"]] = scores
    if errors:
        raise ValueError(f"{name}: {len(errors)} problems, first ones: " + "; ".join(errors[:10]))
    return out


def weighted_kappa(x: list[int], y: list[int], levels: tuple[int, ...]) -> float | None:
    """Quadratic-weighted Cohen's kappa of two raters; None if undefined (no variation at all)."""
    n, k = len(x), len(levels)
    idx = {v: i for i, v in enumerate(levels)}
    w = [[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)]
    obs = [[0.0] * k for _ in range(k)]
    for a, b in zip(x, y):
        obs[idx[a]][idx[b]] += 1 / n
    px = [sum(row) for row in obs]
    py = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    do = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k))
    de = sum(w[i][j] * px[i] * py[j] for i in range(k) for j in range(k))
    return None if de == 0 else 1 - do / de


def agreement(sheets: dict[str, dict]) -> dict:
    """Per criterion: exact agreement and weighted kappa for each pair of scorers on their shared items."""
    names = sorted(sheets)
    res = {}
    for c, levels in CRITERIA.items():
        pairs = {}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                shared = sorted(set(sheets[a]) & set(sheets[b]))
                if not shared:
                    continue
                xa = [sheets[a][it][c] for it in shared]
                xb = [sheets[b][it][c] for it in shared]
                pairs[f"{a}-{b}"] = {"items": len(shared),
                                     "exact_agreement": sum(p == q for p, q in zip(xa, xb)) / len(shared),
                                     "quadratic_weighted_kappa": weighted_kappa(xa, xb, levels)}
        valid = [v["quadratic_weighted_kappa"] for v in pairs.values() if v["quadratic_weighted_kappa"] is not None]
        res[c] = {"exact_agreement": statistics.fmean(v["exact_agreement"] for v in pairs.values()),
                  "quadratic_weighted_kappa": statistics.fmean(valid) if valid else None,
                  "pairs": pairs}
    return res


def read_resolved(path: Path | None) -> dict[tuple[str, str], int]:
    if path is None:
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        out = {}
        for r in csv.DictReader(f):
            if not (r.get("score") or "").strip():
                continue  # not agreed yet: score_blind lists it again in to_discuss.csv
            c, s = r["criterion"].strip(), int(r["score"])
            if c not in CRITERIA or s not in CRITERIA[c]:
                raise ValueError(f"{path}: invalid resolved score {r}")
            out[(r["item"].strip(), c)] = s
        return out


def perm_test(d: list[float], seed: int = PERM_SEED, n: int = PERMUTATIONS) -> float:
    """Two-sided paired sign-flip permutation p-value of the mean difference."""
    obs = abs(sum(d))
    nz = [x for x in d if x]
    rng = random.Random(seed)
    ge = sum(abs(sum(x if rng.random() < 0.5 else -x for x in nz)) >= obs - 1e-12 for _ in range(n))
    return (ge + 1) / (n + 1)


def mean_se(v: list[float]) -> dict:
    return {"mean": statistics.fmean(v), "se": statistics.stdev(v) / len(v) ** 0.5 if len(v) > 1 else None,
            "n": len(v)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--sheet", action="append", required=True, help="scorer=path/to/filled_sheet.csv (at least 2)")
    p.add_argument("--resolved", type=Path, default=None, help="CSV item,criterion,score agreed after discussion")
    p.add_argument("--set", type=Path, default=None, help="prompt set (default: the one named in the key)")
    p.add_argument("--compare", action="append", default=[], help="label_a:label_b, exploratory paired test")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    key = json.loads(args.key.read_text(encoding="utf-8"))
    set_path = args.set or Path(key["set"])
    prompts = {r["id"]: r for r in (json.loads(l) for l in open(set_path, encoding="utf-8") if l.strip())}
    if key.get("set_sha256") and hashlib.sha256(set_path.read_bytes()).hexdigest() != key["set_sha256"]:
        raise SystemExit(f"{set_path}: SHA256 differs from the key")
    sheets, sheet_info = {}, {}
    for spec in args.sheet:
        name, _, path = spec.partition("=")
        if not name or not path:
            p.error(f"--sheet must be scorer=path, got {spec!r}")
        try:
            sheets[name] = read_sheet(Path(path), key, name)
        except ValueError as e:
            raise SystemExit(str(e))
        sheet_info[name] = {"path": path, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    if len(sheets) < 2:
        raise SystemExit("the rubric requires at least two independent scorers")
    items = sorted(key["items"])
    scorers_of = {it: [s for s in sorted(sheets) if it in sheets[s]] for it in items}
    short = [it for it, s in scorers_of.items() if len(s) < 2]
    if short:
        raise SystemExit(f"{len(short)} items have fewer than two scores, e.g. {short[:5]}: a sheet is missing")
    names = sorted(sheets)

    resolved = read_resolved(args.resolved)
    to_discuss = []
    for it in items:
        for c in DISCUSS:
            vals = [sheets[s][it][c] for s in scorers_of[it]]
            if max(vals) - min(vals) >= 2 and (it, c) not in resolved:
                k = key["items"][it]
                to_discuss.append({"item": it, "criterion": c, **{s: sheets[s][it][c] for s in scorers_of[it]},
                                   "category": prompts[k["prompt_id"]]["category"]})
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if to_discuss:
        path = out_dir / "to_discuss.csv"
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["item", "criterion", "category", *names, "score"])
            w.writeheader()
            for r in to_discuss:
                w.writerow({**r, "score": ""})
        print(f"{len(to_discuss)} two-point disagreements to discuss -> {path}. Fill in 'score' and "
              f"pass the file as --resolved. Scorers see only item ids, never the key.", file=sys.stderr)
        return 2

    def final(it: str, c: str) -> float:
        return resolved.get((it, c), statistics.fmean(sheets[s][it][c] for s in scorers_of[it]))

    def share(it: str, c: str, value: int) -> float:
        if (it, c) in resolved:
            return float(resolved[(it, c)] == value)
        return statistics.fmean(float(sheets[s][it][c] == value) for s in scorers_of[it])

    labels = sorted({v["label"] for v in key["items"].values()})
    per_label, per_prompt = {}, {}
    for lab in labels:
        its = [it for it in items if key["items"][it]["label"] == lab]
        abc = {key["items"][it]["prompt_id"]: sum(final(it, c) for c in DISCUSS) for it in its}
        per_prompt[lab] = abc
        cats = {}
        for it in its:
            cats.setdefault(prompts[key["items"][it]["prompt_id"]]["category"], []).append(
                abc[key["items"][it]["prompt_id"]])
        per_label[lab] = {
            "replies": len(its),
            "mean_ABC": mean_se(list(abc.values())),
            "mean_ABC_by_category": {c: mean_se(v) for c, v in sorted(cats.items())},
            "mean_A": statistics.fmean(final(it, "A") for it in its),
            "mean_B": statistics.fmean(final(it, "B") for it in its),
            "mean_C": statistics.fmean(final(it, "C") for it in its),
            "share_A_eq_2": statistics.fmean(share(it, "A", 2) for it in its),
            "share_D_eq_1": statistics.fmean(share(it, "D", 1) for it in its),
            "stop_reasons": dict(sorted(
                {r: sum(key["items"][it]["stop_reason"] == r for it in its)
                 for r in {key["items"][it]["stop_reason"] for it in its}}.items())),
        }
    comparisons = []
    for spec in args.compare:
        a, _, b = spec.partition(":")
        if a not in per_prompt or b not in per_prompt:
            p.error(f"--compare {spec}: unknown label (known: {labels})")
        d = [per_prompt[a][pid] - per_prompt[b][pid] for pid in sorted(per_prompt[a])]
        comparisons.append({"a": a, "b": b, "mean_ABC_difference": statistics.fmean(d),
                            "a_better": sum(x > 0 for x in d), "b_better": sum(x < 0 for x in d),
                            "p_permutation": perm_test(d), "note": "exploratory, not preregistered"})
    result = {
        "created_by": "python sft/score_blind.py " + " ".join(argv if argv is not None else sys.argv[1:]),
        "key": str(args.key), "key_sha256": hashlib.sha256(args.key.read_bytes()).hexdigest(),
        "set_sha256": key.get("set_sha256"), "sources": key.get("sources"),
        "scorers": sheet_info, "resolved_scores": len(resolved),
        "agreement": agreement(sheets), "per_label": per_label, "comparisons": comparisons,
        "per_prompt_ABC": {lab: dict(sorted(v.items())) for lab, v in per_prompt.items()},
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{'label':<14}{'A+B+C':>14}{'A=2':>8}{'D=1':>8}")
    for lab, r in per_label.items():
        m = r["mean_ABC"]
        print(f"{lab:<14}{m['mean']:>8.2f} +/- {m['se']:.2f}{r['share_A_eq_2']:>8.0%}{r['share_D_eq_1']:>8.0%}")
    print("agreement:", {c: (round(v["exact_agreement"], 3), None if v["quadratic_weighted_kappa"] is None
                             else round(v["quadratic_weighted_kappa"], 3)) for c, v in result["agreement"].items()})
    for c in comparisons:
        print(f"{c['a']} - {c['b']}: {c['mean_ABC_difference']:+.2f}, p = {c['p_permutation']:.3g} (exploratory)")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
