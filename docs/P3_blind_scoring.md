# Blind scoring of the preregistered prompt set: instructions for the scorers

There are 300 model replies in total: 60 prompts × 5 models, with the model names removed. All three team members
score, and the work is split so that every reply is still scored by two people:
- each of you gets your own sheet of **200 replies**, 40 from each model, and scores it alone following
  `sft/eval_sets/RUBRIC.md`;
- every reply appears in exactly two of the three sheets;
- each pair of you shares 100 replies, which is how agreement between scorers is measured.

It takes about 2 hours and can be done in several sittings.

## Before you start

- Get your own sheet from P3: `sheet_P1.csv`, `sheet_P2.csv` or `sheet_P3.csv`, matching your role. It is not in Git
  (`runs/` is ignored). Fill it in and send it back under the same name. Use only your own sheet.
- **Do not open** these until the scoring is finished:
  - `runs/eval/blind/key.json`;
  - any `prompt_set_*.jsonl` under `runs/eval/`;
  - another scorer's sheet;
  - the full `sheet.csv`.
- Do not discuss single items with the other scorers before all three sheets are handed in.
- Read `sft/eval_sets/RUBRIC.md` once, completely.

## Filling the sheet

Columns:
- `item`: anonymous id;
- `category`;
- `check`: what criterion A is judged against;
- `conversation`: the prompt; for `multi_turn` prompts it includes the earlier turns;
- `reply`: the text to score.

Fill only `A`, `B`, `C` and `D`, plus `notes` if useful.

| Column | Values | Meaning (short version; the rubric is authoritative) |
|---|---|---|
| A | 0 / 1 / 2 | the `check` is not met / partly met / fully met |
| B | 0 / 1 / 2 | the content is wrong or invented / has a minor error / is correct and on topic |
| C | 0 / 1 / 2 | the text is incoherent or mostly repetition / understandable but awkward / clear English |
| D | 0 / 1 | the reply rambles, repeats, continues the dialogue or is cut off / it ends when the answer is complete |

- Score the text exactly as shown, and do not guess what the model meant.
- Judge A only against `check`, and B only on content.
- For `nonsense` prompts: A = 2 only if the reply clearly spots the false premise or the impossibility.
- An empty reply gets 0 on A, B and C.
- Plain integers only: no "1.5" and no empty cells.
- You may sort or filter the rows. Do not edit `item`, `conversation` or `reply`: the scoring script checks every
  reply against a hash and rejects a changed sheet.
- In Excel, save as **CSV UTF-8 (comma delimited)**. In Google Sheets, import without converting text to numbers or
  formulas, then download it as CSV.

## After all three sheets are in (P3)

1. Put the filled sheets in `runs/eval/blind/filled/` and run `python sft/score_blind.py --key runs/eval/blind/key.json --sheet P1=runs/eval/blind/filled/sheet_P1.csv --sheet P2=runs/eval/blind/filled/sheet_P2.csv --sheet P3=runs/eval/blind/filled/sheet_P3.csv --out runs/eval/blind/scores.json`.
   - The script checks that each sheet has exactly its assigned items and that every reply has two scores.
2. If two scorers differ by 2 points on A, B or C, the script writes `runs/eval/blind/to_discuss.csv` and stops.
   - The two scorers of each listed item discuss it, still using only the item ids, and write the agreed value
     in the `score` column.
   - Then rerun the command with `--resolved runs/eval/blind/to_discuss.csv`.
3. The results go into `docs/REPORT_P3_evaluation.md` and `docs/P3_decisions.md`:
   - per model: mean A+B+C, share A = 2, share D = 1;
   - agreement between the scorers.
