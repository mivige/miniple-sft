"""Read-only page for discussing the 2-point disagreements of the blind scoring (owner: P3).

score_blind.py stops when two scorers of an item differ by 2 points on A, B or C, and writes
to_discuss.csv (item, criterion, category, one column per scorer, empty 'score'). This script
turns that file into one HTML page: for each item the check, the conversation, the reply, the
disputed criteria with every scorer's score, and the scorers' notes. It reads only the filled
sheets, never key.json, so the page stays blind.

    python sft/blind_discuss.py --discuss runs/eval/blind/to_discuss.csv \
        --sheet P1=runs/eval/blind/filled/sheet_P1.csv --sheet P2=... --sheet P3=... \
        --out runs/eval/blind/discuss.html

The agreed score goes in the 'score' column of to_discuss.csv; then rerun score_blind.py with
--resolved runs/eval/blind/to_discuss.csv.
"""
from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path

TEXT = ("category", "check", "conversation", "reply")


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build(discuss: list[dict], sheets: dict[str, list[dict]]) -> str:
    names = list(sheets)
    by_item = {n: {r["item"]: r for r in rows} for n, rows in sheets.items()}
    first = by_item[names[0]]
    order: list[str] = []
    disputes: dict[str, list[dict]] = {}
    for r in discuss:
        it = r["item"]
        if it not in first:
            raise SystemExit(f"{it} is in the discussion file but not in the sheet of {names[0]}")
        for n in names[1:]:
            if it in by_item[n] and any(by_item[n][it][k] != first[it][k] for k in TEXT):
                raise SystemExit(f"{it}: text differs between the sheets of {names[0]} and {n}")
        if it not in disputes:
            order.append(it)
            disputes[it] = []
        disputes[it].append(r)

    e = html.escape
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Blind scoring: disagreements</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}"
        "section{border-top:2px solid #888;padding:1rem 0}pre{white-space:pre-wrap;background:#f4f4f4;"
        "padding:.6rem;border-radius:4px}table{border-collapse:collapse}td,th{border:1px solid #aaa;"
        "padding:.2rem .6rem;text-align:center}.k{font-weight:600}</style></head><body>",
        f"<h1>Blind scoring: {len(discuss)} disagreements on {len(order)} replies</h1>",
        "<p>For each row agree on one score and write it in the <code>score</code> column of "
        "to_discuss.csv. Apply sft/eval_sets/RUBRIC.md; judge the text as shown. "
        "The model behind a reply is not shown and must not be looked up.</p>",
    ]
    for i, it in enumerate(order, 1):
        t = first[it]
        head = "".join(f"<th>{e(n)}</th>" for n in names)
        body = "".join(
            f"<tr><td class='k'>{e(r['criterion'])}</td>"
            + "".join(f"<td>{e(r.get(n, ''))}</td>" for n in names)
            + "<td></td></tr>" for r in disputes[it])
        notes = "".join(f"<li>{e(n)}: {e(by_item[n][it]['notes'])}</li>"
                        for n in names if it in by_item[n] and by_item[n][it]["notes"].strip())
        parts += [
            f"<section><h2>{i}. {e(it)} <small>({e(t['category'])})</small></h2>",
            f"<p class='k'>Check</p><pre>{e(t['check'])}</pre>",
            f"<p class='k'>Conversation</p><pre>{e(t['conversation'])}</pre>",
            f"<p class='k'>Reply</p><pre>{e(t['reply'])}</pre>",
            f"<table><tr><th>criterion</th>{head}<th>agreed</th></tr>{body}</table>",
            f"<p class='k'>Notes</p><ul>{notes}</ul>" if notes else "",
            "</section>",
        ]
    parts.append("</body></html>")
    return "\n".join(parts)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--discuss", type=Path, required=True)
    p.add_argument("--sheet", action="append", required=True, help="scorer=path/to/filled_sheet.csv")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    sheets = {}
    for spec in args.sheet:
        name, _, path = spec.partition("=")
        if not name or not path:
            p.error(f"--sheet must be scorer=path, got {spec!r}")
        sheets[name] = read_rows(Path(path))
    args.out.write_text(build(read_rows(args.discuss), sheets), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
