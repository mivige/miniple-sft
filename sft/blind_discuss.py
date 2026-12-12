"""Page for discussing the 2-point disagreements of the blind scoring and recording the agreed scores (owner: P3).

score_blind.py stops when two scorers of an item differ by 2 points on A, B or C, and writes
to_discuss.csv (item, criterion, category, one column per scorer, empty 'score'). This script
turns that file into one HTML page: for each item the check, the conversation, the reply, the
disputed criteria with every scorer's score, and the scorers' notes. It reads only the filled
sheets, never key.json, so the page stays blind.

    python sft/blind_discuss.py --discuss runs/eval/blind/to_discuss.csv \
        --sheet P1=runs/eval/blind/filled/sheet_P1.csv --sheet P2=... --sheet P3=... \
        --out runs/eval/blind/discuss.html

The page is interactive. In Chrome or Edge, "Open resolved.csv" (a copy of to_discuss.csv) loads the agreed
scores already there; each click on 0/1/2 saves the file in place (File System Access API). Other
browsers can load the file and download the updated copy. Then rerun score_blind.py with
--resolved runs/eval/blind/resolved.csv.
"""
from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path

TEXT = ("category", "check", "conversation", "reply")
LEVELS = {"A": (0, 1, 2), "B": (0, 1, 2), "C": (0, 1, 2)}
RUBRIC = Path(__file__).resolve().parent / "eval_sets" / "RUBRIC.md"

STYLE = """
body{font-family:system-ui,sans-serif;max-width:60rem;margin:0 auto;padding:0 1rem 4rem}
#bar{position:sticky;top:0;background:#fff;border-bottom:2px solid #888;padding:.6rem 0;z-index:1;
     display:flex;gap:1rem;align-items:center;flex-wrap:wrap}
#status{font-weight:600}#status.err{color:#b00}
section{border-top:2px solid #888;padding:1rem 0}section.done h2{color:#2a7}
pre{white-space:pre-wrap;background:#f4f4f4;padding:.6rem;border-radius:4px}
table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:.2rem .6rem;text-align:center}
.k{font-weight:600}label{margin:0 .3rem;cursor:pointer}tr.missing{background:#fdd}
body.only-open section.done{display:none}
"""

SCRIPT = r"""
const fsApi = "showOpenFilePicker" in window;
let handle = null, header = null, rows = null, si = -1, writing = Promise.resolve();
const status = (msg, err) => { const s = document.getElementById("status"); s.textContent = msg; s.className = err ? "err" : ""; };

function parseCSV(text) {
  if (text.charCodeAt(0) === 0xFEFF) text = text.slice(1);
  const out = []; let row = [], f = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (q) {
      if (ch === '"') { if (text[i + 1] === '"') { f += '"'; i++; } else q = false; }
      else f += ch;
    } else if (ch === '"') q = true;
    else if (ch === ",") { row.push(f); f = ""; }
    else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(f); f = ""; out.push(row); row = [];
    } else f += ch;
  }
  if (f !== "" || row.length) { row.push(f); out.push(row); }
  return out.filter(r => r.length > 1 || r[0] !== "");
}
const field = v => /[",\r\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
const toCSV = () => "﻿" + [header, ...rows].map(r => r.map(field).join(",")).join("\r\n") + "\r\n";

function load(text, name) {
  const all = parseCSV(text), h = all[0] || [];
  const ii = h.indexOf("item"), ci = h.indexOf("criterion");
  si = h.indexOf("score");
  if (ii < 0 || ci < 0 || si < 0) { status(name + ": columns item, criterion and score not found", true); return; }
  header = h; rows = all.slice(1).map(r => { while (r.length < h.length) r.push(""); return r; });
  const where = new Map(rows.map((r, n) => [r[ii].trim() + "|" + r[ci].trim(), n]));
  let missing = 0, used = new Set();
  document.querySelectorAll("tr[data-item]").forEach(tr => {
    const n = where.get(tr.dataset.item + "|" + tr.dataset.crit);
    tr.classList.toggle("missing", n === undefined);
    tr.querySelectorAll("input,button").forEach(x => { x.disabled = n === undefined; });
    if (n === undefined) { missing++; delete tr.dataset.row; return; }
    used.add(n); tr.dataset.row = n;
    const v = rows[n][si].trim();
    tr.querySelectorAll("input").forEach(x => { x.checked = x.value === v; });
  });
  const extra = rows.length - used.size;
  refresh();
  status(name + " loaded" + (missing ? "; " + missing + " disputed rows not in the file (red)" : "")
         + (extra ? "; " + extra + " rows of the file are not on this page" : ""), missing > 0);
  document.getElementById("download").disabled = false;
}

function refresh() {
  const trs = [...document.querySelectorAll("tr[data-item]")];
  const agreed = trs.filter(tr => tr.dataset.row !== undefined && rows[tr.dataset.row][si].trim() !== "").length;
  document.getElementById("progress").textContent = agreed + " / " + trs.length + " agreed";
  document.querySelectorAll("section[data-item]").forEach(s => {
    const t = [...s.querySelectorAll("tr[data-item]")];
    s.classList.toggle("done", t.every(tr => tr.dataset.row !== undefined && rows[tr.dataset.row][si].trim() !== ""));
  });
}

function save() {
  if (!handle) { status("not saved to disk: use Download resolved.csv", true); return; }
  const data = toCSV();
  writing = writing.then(async () => {
    const w = await handle.createWritable(); await w.write(data); await w.close();
    status("saved to " + handle.name + " at " + new Date().toLocaleTimeString());
  }).catch(e => status("NOT saved: " + e.message, true));
}

function setScore(tr, v) {
  if (!rows || tr.dataset.row === undefined) return;
  rows[tr.dataset.row][si] = v;
  if (v === "") tr.querySelectorAll("input").forEach(x => { x.checked = false; });
  refresh(); save();
}

document.addEventListener("change", e => {
  if (e.target.matches("tr[data-item] input")) setScore(e.target.closest("tr"), e.target.value);
  if (e.target.id === "onlyopen") document.body.classList.toggle("only-open", e.target.checked);
});
document.addEventListener("click", e => {
  if (e.target.matches("tr[data-item] button")) setScore(e.target.closest("tr"), "");
});
document.getElementById("open").addEventListener("click", async () => {
  if (fsApi) {
    let h;
    try { [h] = await showOpenFilePicker({types: [{description: "CSV", accept: {"text/csv": [".csv"]}}]}); }
    catch (e) { return; }
    if (await h.requestPermission({mode: "readwrite"}) !== "granted") { status("write permission refused", true); return; }
    handle = h;
    load(await (await h.getFile()).text(), h.name);
  } else document.getElementById("picker").click();
});
document.getElementById("picker").addEventListener("change", async e => {
  const f = e.target.files[0]; if (f) load(await f.text(), f.name);
});
document.getElementById("download").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([toCSV()], {type: "text/csv"}));
  a.download = "resolved.csv"; a.click(); URL.revokeObjectURL(a.href);
});
window.addEventListener("beforeunload", e => { if (rows && !handle) e.preventDefault(); });
if (!fsApi) document.getElementById("nofs").hidden = false;
"""


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build(discuss: list[dict], sheets: dict[str, list[dict]], rubric: str | None = None) -> str:
    names = list(sheets)
    by_item = {n: {r["item"]: r for r in rows} for n, rows in sheets.items()}
    first = by_item[names[0]]
    order: list[str] = []
    disputes: dict[str, list[dict]] = {}
    for r in discuss:
        it = r["item"]
        if it not in first:
            raise SystemExit(f"{it} is in the discussion file but not in the sheet of {names[0]}")
        if r["criterion"] not in LEVELS:
            raise SystemExit(f"{it}: criterion {r['criterion']!r} is not discussed (only A, B, C)")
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
        f"<style>{STYLE}</style></head><body>",
        f"<h1>Blind scoring: {len(discuss)} disagreements on {len(order)} replies</h1>",
        "<div id='bar'><button id='open'>Open resolved.csv</button>"
        "<input type='file' id='picker' accept='.csv' hidden>"
        "<button id='download' disabled>Download resolved.csv</button>"
        "<span id='progress'></span><label><input type='checkbox' id='onlyopen'> only open</label>"
        "<span id='status'>Open resolved.csv (a copy of to_discuss.csv) to start.</span></div>",
        "<p id='nofs' hidden><b>This browser cannot save in place:</b> use Chrome or Edge, or press "
        "Download resolved.csv at the end and replace runs/eval/blind/resolved.csv with it.</p>",
        "<p>For each disputed criterion agree on one score and click it; the file is saved at every click. "
        "&times; clears it. Apply the rubric and judge the text as shown. The model behind a reply is not "
        "shown and must not be looked up.</p>",
    ]
    if rubric:
        parts.append(f"<details><summary>Rubric (sft/eval_sets/RUBRIC.md)</summary><pre>{e(rubric)}</pre></details>")
    for i, it in enumerate(order, 1):
        t = first[it]
        head = "".join(f"<th>{e(n)}</th>" for n in names)
        body = ""
        for r in disputes[it]:
            c = r["criterion"]
            radios = "".join(f"<label><input type='radio' name='{e(it)}|{e(c)}' value='{v}' disabled> {v}</label>"
                             for v in LEVELS[c])
            body += (f"<tr data-item='{e(it)}' data-crit='{e(c)}'><td class='k'>{e(c)}</td>"
                     + "".join(f"<td>{e(r.get(n, ''))}</td>" for n in names)
                     + f"<td>{radios}<button title='clear' disabled>&times;</button></td></tr>")
        notes = "".join(f"<li>{e(n)}: {e(by_item[n][it]['notes'])}</li>"
                        for n in names if it in by_item[n] and by_item[n][it]["notes"].strip())
        parts += [
            f"<section data-item='{e(it)}'><h2>{i}. {e(it)} <small>({e(t['category'])})</small></h2>",
            f"<p class='k'>Check</p><pre>{e(t['check'])}</pre>",
            f"<p class='k'>Conversation</p><pre>{e(t['conversation'])}</pre>",
            f"<p class='k'>Reply</p><pre>{e(t['reply'])}</pre>",
            f"<table><tr><th>criterion</th>{head}<th>agreed</th></tr>{body}</table>",
            f"<p class='k'>Notes</p><ul>{notes}</ul>" if notes else "",
            "</section>",
        ]
    parts.append(f"<script>{SCRIPT}</script></body></html>")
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
    rubric = RUBRIC.read_text(encoding="utf-8") if RUBRIC.exists() else None
    args.out.write_text(build(read_rows(args.discuss), sheets, rubric), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
