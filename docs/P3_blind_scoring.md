# Blind scoring of the preregistered prompt set: instructions for the scorers

You will get a file with 300 model replies. There are 60 prompts and 5 models, and the model names are
removed. Score every reply on your own, following `sft/eval_sets/RUBRIC.md`. It takes about 2–3 hours,
and it can be done in several sittings.

## Before you start

- Get `sheet.csv` from P3. It is not in Git (`runs/` is ignored). Save a copy as `sheet_<your initials>.csv` and
  work only on that copy.
- **Do not open** these until the scoring is finished:
  - `runs/eval/blind/key.json`;
  - any `prompt_set_*.jsonl` under `runs/eval/`;
  - another scorer's sheet.
- Do not discuss single items with the other scorers before both sheets are handed in.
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

## After both sheets are in (P3)

1. Run `python sft/score_blind.py --key runs/eval/blind/key.json --sheet <s1>=sheet_<s1>.csv --sheet <s2>=sheet_<s2>.csv --out runs/eval/blind/scores.json`.
2. If two scorers differ by 2 points on A, B or C, the script writes `runs/eval/blind/to_discuss.csv` and stops.
   - The scorers discuss those items, still using only the item ids, and write the agreed value in the `score` column.
   - Then rerun the command with `--resolved runs/eval/blind/to_discuss.csv`.
3. The results go into `docs/REPORT_P3_evaluation.md` and `docs/P3_decisions.md`:
   - per model: mean A+B+C, share A = 2, share D = 1;
   - agreement between the scorers.
