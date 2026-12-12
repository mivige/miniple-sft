# Blind scoring of the preregistered prompt set: instructions for the scorers

There are 300 model replies: 60 prompts × 5 models, with the model names removed. All three team members score all
300 replies, each alone, following `sft/eval_sets/RUBRIC.md`. Every reply therefore gets three independent scores.
It takes about 3 hours and can be done in several sittings.

## Before you start

- Get your own copy from P3: `sheet_P1.csv`, `sheet_P2.csv` or `sheet_P3.csv`, matching your role. The three copies
  are identical, and the file is not in Git (`runs/` is ignored). Fill in your copy and send it back under the same
  name.
- **Do not open** these until the scoring is finished:
  - `runs/eval/blind/key.json`;
  - any `prompt_set_*.jsonl` under `runs/eval/`;
  - another scorer's filled sheet.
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

**Optional:** `sft/blind_scorer.html` (by P2). Open it in Chrome or Edge and choose your sheet.
- It shows one reply per screen with the rubric as buttons (keys 0/1/2), and only the rows that are not yet scored.
- It saves into the same CSV after every change, so you can score in several sittings. In Firefox, use
  *Download CSV* instead.
- It writes only `A`–`D` and `notes`, and makes no network requests.
- P3 checked that the sheet it writes back passes the reply-hash check of `sft/score_blind.py`.
- Use either the page or a spreadsheet for your sheet, not both. If you later open a file saved by the page in Excel,
  import it as UTF-8.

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
   - The script checks that each sheet has all 300 items, unaltered, with valid scores.
2. If any two scorers differ by 2 points on A, B or C, the script writes `runs/eval/blind/to_discuss.csv` and stops.
   - Copy it to `runs/eval/blind/resolved.csv`.
   - Build the discussion page:
     `python sft/blind_discuss.py --discuss runs/eval/blind/to_discuss.csv --sheet P1=runs/eval/blind/filled/sheet_P1.csv --sheet P2=runs/eval/blind/filled/sheet_P2.csv --sheet P3=runs/eval/blind/filled/sheet_P3.csv --out runs/eval/blind/discuss.html`.
     It shows each reply with the three scores and the notes, never the model.
   - Open the page in Chrome or Edge and press **Open resolved.csv**; allow editing.
   - The three scorers discuss each row, apply the rubric, and click the agreed value. Each click saves it in the `score`
     column of `resolved.csv`, and × clears it.
   - The page shows how many rows are agreed; "only open" hides the replies already settled.
   - Reopening the page and the file restores the scores already agreed.
   - Other browsers cannot save in place. There, press **Download resolved.csv** at the end and replace the file.
   - Then rerun the command with `--resolved runs/eval/blind/resolved.csv`. Rows with an empty score are listed again
     in `to_discuss.csv`.
3. The results go into `docs/REPORT_P3_evaluation.md` and `docs/P3_decisions.md`:
   - per model: mean A+B+C, share A = 2, share D = 1;
   - agreement between the scorers.
