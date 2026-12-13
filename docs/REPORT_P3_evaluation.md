# Evaluation and results (Track E) – draft, P3

Draft of the evaluation part of the team report (`templates/REPORT.md`): the protocol goes into
*Method* and *Reproduction*, the tables into *Results*, the analysis into *Interpretation* and
*Cost and limitations*. Status on 2026-12-12:
- the protocol is frozen;
- evaluated:
  - the base model;
  - the three arms × three seeds, on dev and test;
  - a full-data control at LR 0.1×;
  - the LR-grid pilots;
- the preregistered set has been scored blind by the three team members, and the disagreements have been discussed (3.8);
- the failure cases have been selected with P1, with P1's data counts (section 5).

Source of every number: `docs/P3_decisions.md` and the JSON files under `runs/eval/`.

## 1. Evaluation protocol

**Models.** The 50B base model `baselines/50b/final_l3_mix.pt` (SHA256 `957249a4…7898`) and every
SFT checkpoint from P2, identified by its SHA256 and checked before each evaluation. Final
checkpoints: control, treatment A (all-token loss) and treatment B (train without `smol-contraints`),
all one epoch at LR 0.3× (`docs/SFT_LEDGER.md`).

**Splits.** Decisions are taken on `dev` (2,000 conversations, 1,254,252 assistant loss tokens). `test`
(2,000 conversations, 1,269,667 loss tokens) is used once, for the final checkpoints only. IFEval, the
preregistered set and the retention benchmarks are separate from both splits.

**Prompting conditions.** Every prompt is built with `sft/chat_template.render_prompt()` (`chat`). The
base model has never seen the chat tokens, so it is also evaluated with a plain-text prompt (`plain`:
`<|bos|>User: …\n\nAssistant:`, extra stop string `"\nUser:"`); both base conditions are reported. SFT
checkpoints: `chat` only.

**Decoding (frozen).** `sft/chat_generate.py`: greedy, FP32 with TF32 off, batch size 1, stop at
`<|assistant_end|>` or `<|bos|>`, max 1,280 new tokens for IFEval (the harness's `max_gen_toks`) and 512
for the preregistered set. The KV cache uses SDPA because FlashAttention is not available on our GPUs;
greedy tokens are identical with and without the cache (checked on the base and the pilot, 400 and
1,000 tokens).

**Metrics.**

| Metric | Definition | Script |
|---|---|---|
| Held-out assistant-token loss | Full-vocabulary CE on the assistant targets (`mask[1:] == 1`, content + `<\|assistant_end\|>`), token-weighted mean over the split, FP32 | `sft/eval_assistant_loss.py` |
| IFEval | Frozen subset of `google/IFEval@966cd895` (509 prompts, 782 instructions), official verifier of lm-evaluation-harness `d6de8164`; prompt-level and instruction-level accuracy, strict and loose, reported separately | `sft/eval_ifeval.py` |
| Preregistered set | 60 prompts in 5 categories (format, brief, nonsense, multi-turn, task), rubric A/B/C 0–2 + D clean ending 0/1, blind human scoring | `sft/eval_sets/`, `sft/blind_sheet.py` |
| Retention | HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`, full sets, zero-shot | `scripts/evaluate.py` |
| Frozen CE | Full-vocabulary next-token CE on the frozen 128 × 2048 validation set | `scripts/evaluate_loss.py` |
| Reply diagnostics | Stop reasons, reply length, replies with one line repeated ≥ 5 times (descriptive only, defined after seeing the pilot) | `sft/eval_checkpoint.py` |

**IFEval subset.** It is defined by rules on instruction types only, fixed before any model output was
looked at:
- the 31 prompts that ask for a non-English reply (`language:response_language`) are dropped, because
  the model and tokenizer are English-only;
- the one prompt that asks for at least 1,200 words is dropped, because it cannot fit in 1,280 tokens.
  The limit is about 972 words, measured on the dev replies.

**Preregistered set and rubric.** Written and committed with their SHA256 before any output on these
prompts was generated (commit `92c015a`). Outputs of all models are shuffled with a fixed seed and
anonymized. At least two team members score each reply independently; inter-rater agreement is
reported. No LLM judge is used.
- **Sheet.** `sft/blind_sheet.py` writes `sheet.csv` (shuffled, model names removed) and a separate `key.json`. The key
  stores the SHA256 of every reply, so a filled sheet whose rows were edited or misaligned is rejected.
- **Scoring.** `sft/score_blind.py` applies the rubric:
  - agreement per criterion: exact agreement and quadratic-weighted Cohen's kappa;
  - 2-point disagreements on A/B/C are listed for discussion, and the agreed score is recorded;
  - otherwise the scorers' mean is used;
  - per model: mean A+B+C (overall and per category), share A = 2, share D = 1.
- **Models in the sheet.** Base `plain` and `chat`, and control, A and B at seed 1337: 300 replies.
- **Scorers.** All three team members score all 300 replies independently, so every reply has three scores.
  Agreement is reported per pair of scorers.
- **Instructions for the scorers.** In `docs/P3_blind_scoring.md`.

**Decontamination.** The tuning data are checked against both evaluation sets with P1's normalization
and 13-gram hashes (`sft/eval_decontam.py`, frozen match file SHA256 `bb4132f3…`).
- **IFEval templates.** `smol-contraints` reuses the IFEval instruction templates. The 13-grams of the
  verifier's own instruction descriptions are therefore not counted: with them, 70/2,000 dev
  conversations match, all on template phrases only; without them, 4/2,000 match.
- **Short texts.** Texts under 13 words are matched as whole-word substrings.
- **Train counts.** On the train data (`data/sft_decontam`, used by every final run), 483 of 468,971
  conversations were removed: 480 `smol-contraints`, 2 `smol-magpie-ultra-short`, 1
  `everyday-conversations`. Dev and test are unchanged; 4 dev and 1 test conversation still match and
  are kept, so the splits stay identical for every model.

**Correctness checks.**
- **Loss cross-check with P2.** P3's evaluator is independent of the trainer. On the same pilot
  checkpoint and dev file, it gives 1.210638 (FP16) and 1.210605 (FP32); P2's trainer gives 1.21063.
  The loss-token count is identical: 1,254,252.
- **Sanity check against `docs/BASELINE.md`.** The base model under the P3 setup (SDPA, BF16) gives:
  frozen CE 2.799782 vs 2.799718; HellaSwag +0.07 pp, PIQA −0.22 pp, ARC-E −0.04 pp, ARC-C +0.43 pp.
  Every difference is below one standard error. Base and SFT are therefore always compared under the
  same P3 setup, never against the `BASELINE.md` numbers.
- **Unit tests.** `tests/test_eval_assistant_loss.py`, `test_chat_generate.py`, `test_eval_decontam.py`,
  `test_eval_checkpoint.py` and `test_score_blind.py` (24 tests). They cover:
  - shifted assistant-only targets;
  - padding invariance;
  - token-weighted mean;
  - KV cache equal to a full forward beyond the local window;
  - decontamination matching;
  - the SHA256 guard;
  - the blind sheet (no model names, reply hashes);
  - the optional split across three scorers (every reply scored exactly twice);
  - the scoring: agreement, the 2-point disagreements and their resolution, rejection of invalid or altered sheets.

## 2. Reproduction

One command per checkpoint (resumable; writes `summary.json`):

```
python sft/eval_checkpoint.py --checkpoint <ckpt.pt> --expected-sha256 <sha256> \
    --out-dir runs/eval/<name> --split dev             # every checkpoint
python sft/eval_checkpoint.py --checkpoint <ckpt.pt> --expected-sha256 <sha256> \
    --out-dir runs/eval/<name> --split test --steps loss   # final checkpoints only
python sft/eval_checkpoint.py --checkpoint baselines/50b/final_l3_mix.pt \
    --out-dir runs/eval/base50b --conditions plain chat    # base model
```

Preregistered set, blind scoring:

```
python sft/blind_sheet.py --set sft/eval_sets/prompt_set.jsonl --seed 20261207 --out-dir runs/eval/blind \
    --gen base_plain=runs/eval/base50b/prompt_set_plain.jsonl --gen base_chat=runs/eval/base50b/prompt_set_chat.jsonl \
    --gen control=runs/eval/final_control/prompt_set_chat.jsonl --gen trtA=runs/eval/final_trtA/prompt_set_chat.jsonl \
    --gen trtB=runs/eval/final_trtB/prompt_set_chat.jsonl
python sft/score_blind.py --key runs/eval/blind/key.json --sheet P1=runs/eval/blind/filled/sheet_P1.csv \
    --sheet P2=runs/eval/blind/filled/sheet_P2.csv --sheet P3=runs/eval/blind/filled/sheet_P3.csv \
    --resolved runs/eval/blind/resolved.csv \
    --compare trtA:control --compare trtB:control --compare control:base_plain --compare base_plain:base_chat \
    --out runs/eval/blind/scores.json
```

Without `--resolved`, the script writes `to_discuss.csv` and stops. `sft/blind_discuss.py` turns that file into the
discussion page, which saves the agreed scores into `resolved.csv` (`docs/P3_blind_scoring.md`).

Post-hoc analyses (CPU): `python sft/ifeval_echo.py --runs <run>/ifeval_chat ... --out runs/eval/ifeval_echo.json`
and `python sft/failure_candidates.py --out runs/eval/failure_candidates.md`.

Chat inference, the same generator as in the evaluation:
`python sft/chat_generate.py --checkpoint <ckpt.pt> --prompt "..."`.

Environment: Windows 11, RTX 5070 (sm_120), Python 3.12.10, torch 2.8.0+cu128,
lm-evaluation-harness `d6de8164` (editable install), datasets 5.0.1, langdetect 1.0.9,
immutabledict 4.3.1, nltk 3.10.4.

## 3. Results

SFT arms: mean ± sample standard deviation over 3 training seeds (1337, 1338, 1339). The per-seed values are in
`docs/P3_decisions.md`. Decoding is greedy, so the seed is the only source of variation. In the column
headers, ± is the harness's standard error of one benchmark run. Base and SFT are measured under the same P3 setup.

### 3.1 Main table

Arms (P2, `docs/SFT_LEDGER.md`):
- **control**: response-only loss on `data/sft_decontam`;
- **treatment A**: loss on all tokens;
- **treatment B**: the control recipe without `smol-contraints` in train.

All three use the full data, 1 epoch and LR 0.3×. The base model is shown under both prompting conditions; SFT
checkpoints use `chat`.

| Metric | Base plain | Base chat | Control | Treatment A | Treatment B |
|---|---:|---:|---:|---:|---:|
| **Test assistant-token loss** | 1.8852 | | **1.1139 ± 0.0004** | 1.1164 ± 0.0004 | 1.1206 ± 0.0005 |
| Dev assistant-token loss | 1.8879 | | 1.1172 ± 0.0005 | 1.1196 ± 0.0003 | 1.1263 ± 0.0002 |
| IFEval prompt-level strict | 22.40% | 22.00% | 19.4 ± 0.8% | 19.2 ± 2.0% | 9.7 ± 0.2% |
| IFEval instruction-level strict | 34.53% | 34.65% | 31.5 ± 0.6% | 32.1 ± 2.7% | 19.4 ± 1.2% |
| IFEval prompt-level loose | 24.36% | 24.17% | 21.2 ± 1.1% | 21.3 ± 2.1% | 11.0 ± 0.3% |
| IFEval instruction-level loose | 36.45% | 36.83% | 33.7 ± 0.3% | 34.0 ± 2.6% | 21.6 ± 0.9% |
| Preregistered set, mean A+B+C (0–6), ± SE over 60 prompts, seed 1337 | 0.94 ± 0.18 | 0.14 ± 0.07 | 3.54 ± 0.22 | 3.58 ± 0.22 | 3.56 ± 0.25 |
| Preregistered set, share A = 2, seed 1337 | 6.1% | 0.0% | 24.4% | 25.0% | 34.4% |
| Preregistered set, share D = 1, seed 1337 | 36.1% | 1.7% | 92.8% | 89.4% | 86.7% |
| HellaSwag `acc_norm` (± 0.48) | 39.29% | | 35.77 ± 0.12% | 36.77 ± 0.19% | 35.62 ± 0.15% |
| PIQA `acc` (± 1.1) | 67.74% | | 63.60 ± 0.41% | 63.22 ± 0.41% | 63.57 ± 0.52% |
| ARC-Easy `acc` (± 1.0) | 58.33% | | 50.62 ± 0.12% | 49.23 ± 0.23% | 50.79 ± 0.52% |
| ARC-Challenge `acc_norm` (± 1.3) | 28.07% | | 26.14 ± 0.18% | 26.05 ± 0.62% | 25.65 ± 0.18% |
| Frozen CE | 2.7998 | | 3.4526 ± 0.0007 | 3.3331 ± 0.0040 | 3.4500 ± 0.0035 |

Loss and multiple-choice metrics do not depend on the prompting condition, so the base has one value for
them. The preregistered set was scored for seed 1337 only (300 replies), so its SFT cells are single runs, not
3-seed means (3.8). Treatment B's loss is not a neutral comparison: dev and test contain `smol-contraints` conversations,
which B never trained on.

### 3.2 Paired comparisons

**IFEval.** Exact two-sided McNemar test on the 509 paired prompt-level strict outcomes, pairing each arm with
the control of the same seed. It was announced in the earlier draft, before any final result.
- The pooled column adds a test chosen after the seed-1337 results: a sign-flip permutation test over the 509
  prompts, on each prompt's pass rate averaged over the 3 seeds (100,000 permutations).
- There is no correction for multiple tests.

| Comparison: only first / only second passes, p | Seed 1337 | Seed 1338 | Seed 1339 | 3 seeds pooled |
|---|---|---|---|---|
| control vs base (chat) | 60 / 69, p = 0.48 | 66 / 79, p = 0.32 | 60 / 77, p = 0.17 | — |
| control vs treatment A | 29 / 35, p = 0.53 | 30 / 26, p = 0.69 | 35 / 29, p = 0.53 | +0.3 pp, p = 0.84 |
| control vs treatment B | 66 / 13, p = 1.1 × 10⁻⁹ | 62 / 13, p = 8.4 × 10⁻⁹ | 63 / 16, p = 9.4 × 10⁻⁸ | +9.8 pp, p < 10⁻⁵ |

**Held-out loss.** Each arm minus the control of the same seed, paired t-test over the 3 seeds:

| Difference | Seed 1337 | Seed 1338 | Seed 1339 | Mean, t(2), p |
|---|---:|---:|---:|---|
| Test loss, A − control | +0.00259 | +0.00259 | +0.00255 | +0.0026, t = 224, p = 2 × 10⁻⁵ |
| Test loss, B − control | +0.00614 | +0.00775 | +0.00622 | +0.0067, t = 12.8, p = 0.006 |
| Dev loss, A − control | +0.00221 | +0.00230 | +0.00255 | +0.0024, t = 23.3, p = 0.002 |
| Dev loss, B − control | +0.00854 | +0.00924 | +0.00936 | +0.0091, t = 35.4, p = 0.0008 |

**IFEval seed noise.** Prompts (of 509) that pass on only one or two of the three seeds:
- control: 97;
- A: 91;
- B: 58.

### 3.3 Reply diagnostics

SFT columns: mean ± SD over 3 seeds.

| | Base plain | Base chat | Control | Treatment A | Treatment B |
|---|---:|---:|---:|---:|---:|
| IFEval: stops at `<\|assistant_end\|>` (of 509) | — | 0 | 365 ± 11 | 350 ± 20 | 364 ± 12 |
| IFEval: hits the 1,280-token limit | 422 | 442 | 144 ± 11 | 159 ± 20 | 145 ± 12 |
| IFEval: median reply length (tokens) | 1,280 | 1,280 | 235 ± 9 | 240 ± 42 | 185 ± 21 |
| IFEval: replies with a line repeated ≥ 5× | 258 | 45 | 88 ± 13 | 99 ± 25 | 77 ± 14 |
| Preregistered set: stops at `<\|assistant_end\|>` (of 60) | — | 0 | 57 ± 0 | 54 ± 2 | 54 ± 2 |

### 3.4 IFEval by instruction type

Strict instruction accuracy for selected types, mean of 3 seeds for SFT. The full tables are in each `results.json`.

| Type | n | Base chat | Control | Treatment A | Treatment B |
|---|---:|---:|---:|---:|---:|
| `detectable_format:title` | 35 | 86% | 85% | 87% | 6% |
| `detectable_format:constrained_response` | 10 | 30% | 73% | 100% | 23% |
| `detectable_content:number_placeholders` | 25 | 44% | 41% | 25% | 5% |
| `detectable_format:multiple_sections` | 14 | 21% | 40% | 55% | 17% |
| `detectable_format:number_bullet_lists` | 31 | 10% | 28% | 35% | 2% |
| `keywords:forbidden_words` | 49 | 6% | 41% | 40% | 40% |
| `keywords:existence` | 37 | 84% | 20% | 25% | 22% |
| `combination:repeat_prompt` | 40 | 28% | 0% | 0% | 3% |

### 3.5 Forgetting vs learning rate (pilots and a full-data control at 0.1×)

The rows of this table come from two sources:
- **LR-grid pilots of P2.** 150k conversations of `data/sft` (not decontaminated), 1 epoch, seed 1337. Only loss, frozen CE
  and retention were measured, not IFEval.
- **Final control rows.** Full `data/sft_decontam`, 1 epoch. The 0.3× row is the mean of 3 seeds; the 0.1× row is one
  seed (1337), a probe requested by P2, not a fourth arm.

| Checkpoint | Dev loss | Frozen CE | HellaSwag | PIQA | ARC-E | ARC-C | Mean of 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 1.8879 | 2.7998 | 39.29 | 67.74 | 58.33 | 28.07 | 48.36 |
| pilot 0.03× | 1.3458 | 2.9540 | 39.35 | 66.87 | 55.60 | 28.33 | 47.54 |
| pilot 0.1× | 1.2538 | 3.0677 | 38.67 | 66.16 | 55.51 | 26.19 | 46.63 |
| pilot 0.3× | 1.2106 | 3.2901 | 36.59 | 64.64 | 53.11 | 26.62 | 45.24 |
| pilot 0.6× | 1.2240 | 3.5226 | 34.53 | 61.97 | 49.24 | 26.19 | 42.99 |
| pilot 1× | 1.2575 | 3.7231 | 32.68 | 61.32 | 46.04 | 25.26 | 41.32 |
| final control 0.1× (full data, 1 seed) | 1.1536 | 3.1810 | 37.97 | 66.00 | 54.34 | 26.02 | 46.08 |
| final control 0.3× (full data, 3 seeds) | 1.1172 | 3.4526 | 35.77 | 63.60 | 50.62 | 26.14 | 44.03 |

IFEval of the full-data control at 0.1× is lower than at 0.3× on the same seed:
- prompt strict 16.5% vs 20.2%: 27 prompts pass only at 0.1×, 46 only at 0.3×, McNemar p = 0.034;
- instruction strict 29.4% vs 31.7%;
- test loss 1.1507 vs 1.1142.

Seed 1337 is the control's best seed on IFEval. Against the other two control seeds the difference is smaller
(prompts passing only at 0.1× / only at 0.3×):
- seed 1338: 30 / 45, p = 0.11;
- seed 1339: 26 / 37, p = 0.21;
- control mean: 19.4%, so −2.9 pp.

The sign is the same in all three comparisons, but one 0.1× seed does not establish the drop.

It still ends its replies: 375/509 stop at `<|assistant_end|>`, the median reply is 178 tokens, and 81 replies have a
line repeated ≥ 5×.

### 3.6 Training curves (with P2)

P2's logs (`metrics.jsonl` of the 9 finals and the 0.1× control) and `sft/plot_curves.py` give
`docs/figures/sft/finals.png`: train and dev loss against non-padding input tokens. P3 checked the logs:
- no duplicated records and no NaN;
- 468,488 training conversations (control), as expected after decontamination;
- the final dev loss is within 4e-5 of P3's own FP32 evaluation for all 10 runs;
- the dev points recomputed from the delivered logs are identical to P2's `dev_points.csv`.

Dev assistant-token loss during training. The LR is constant until update 3,871 (70%), then decays linearly
to 0. Control and A have 5,530 or 5,531 updates each. B is left out: it has fewer updates (5,423 or 5,424), so its
decay starts earlier and equal updates are not comparable.

| Update | Control, mean of 3 seeds | A − control (seeds 1337 / 1338 / 1339) | 0.1× − control (seed 1337) |
|---:|---:|---|---:|
| 500 | 1.3654 | −0.0013 / −0.0009 / −0.0020 | +0.0113 |
| 1500 | 1.2784 | −0.0012 / −0.0013 / −0.0015 | −0.0014 |
| 2500 | 1.2412 | −0.0021 / −0.0017 / −0.0018 | −0.0083 |
| 3500 | 1.2172 | −0.0017 / −0.0013 / −0.0013 | −0.0121 |
| 4000 | 1.2041 | −0.0020 / −0.0014 / −0.0020 | −0.0107 |
| 4500 | 1.1705 | −0.0001 / −0.0006 / +0.0004 | +0.0057 |
| 5000 | 1.1392 | +0.0010 / +0.0012 / +0.0015 | +0.0230 |
| 5500 | 1.1175 | +0.0022 / +0.0023 / +0.0026 | +0.0358 |

- Dev loss falls until the end: in all 10 runs the last evaluation is the best one, so nothing suggests
  overfitting within the single epoch.
- A is slightly *below* the control while the LR is constant, and crosses above it only during the decay, on every
  seed. The final +0.0024 is therefore an end-of-run difference, not a constant offset.
- The 0.1× control is below the 0.3× control from about update 1,500 to 4,000 and ends 0.036 above it. Mid-run dev
  points do not rank learning rates; only final values are compared.
- A's train loss is an all-token loss and is not comparable with the other arms, so it has its own panel.

### 3.7 IFEval and copying the prompt (post hoc)

The failure-case review showed that the base model, in `chat`, usually starts its reply by repeating the
request. Many IFEval checks are met by the request text itself:
- the `<<title>>` example;
- the required keywords;
- the answer options of `constrained_response`;
- the request that `repeat_prompt` asks to copy.

`sft/ifeval_echo.py` measures this.
- *Prompt as reply*: the official verifier applied to the prompt text itself, used as the reply.
- *Echo*: the reply's first 40 words contain 8 consecutive words from the start of the prompt.
- *By echo*: an instruction is counted here when the reply echoes the prompt and the prompt alone also
  passes that instruction.

Both rules were written after seeing the outputs. The counts show that the copied prompt is enough to pass,
not that it is the cause.

| Replies | Echo the prompt (of 509) | IFEval prompt strict | Prompt-level passes with echo, where the prompt alone also passes | Instructions passed, of which by echo |
|---|---:|---:|---:|---:|
| Prompt text used as the reply | — | **26.5%** | — | 37.3% of 782 |
| Base, chat | 401 | 22.0% | 68 of 112 | 160 of 271 |
| Base, plain | 248 | 22.4% | 35 of 114 | 86 of 270 |
| Control, seeds 1337 / 1338 / 1339 | 14 / 19 / 20 | 20.2 / 19.4 / 18.7% | 1 / 0 / 3 | 6 / 5 / 8 |
| Treatment A, seed 1337 | 16 | 21.4% | 2 of 109 | 7 of 268 |
| Treatment B, seed 1337 | 27 | 9.8% | 3 of 50 | 9 of 150 |

- **The trivial reply wins.** Returning the prompt unchanged scores higher on prompt-level strict than every
  model we evaluated.
- **The base relies on the copy.**
  - In `chat`, 68 of its 112 passing prompts echo the request, and the request alone passes them.
  - The same holds for 28 of its 31 `keywords:existence` passes and 28 of its 30 `title` passes.
- **SFT almost never copies.**

So the base's IFEval score is mostly not instruction following. The SFT models reach a similar score mostly
without the copy. We report IFEval as is, since the subset and verifier are frozen, and read it with this table.

### 3.8 Preregistered set, blind human scoring

**Setup.**
- 60 prompts × 5 models: base `plain`, base `chat`, and control, A and B at seed 1337, for 300 replies.
- All three team members scored all 300 independently, from the shuffled sheet without model names.
- Criteria (`sft/eval_sets/RUBRIC.md`):
  - A: follows the item's check, 0–2;
  - B: content correct and relevant, 0–2;
  - C: fluent and coherent, 0–2;
  - D: ends cleanly, 0/1.

**Agreement between the scorers** (300 replies; quadratic-weighted Cohen's κ, mean over the three pairs):

| Criterion | Exact agreement | κ | κ per pair (P1-P2, P1-P3, P2-P3) |
|---|---:|---:|---|
| A | 74.0% | 0.67 | 0.68, 0.67, 0.66 |
| B | 80.3% | 0.80 | 0.82, 0.80, 0.78 |
| C | 84.9% | 0.82 | 0.82, 0.83, 0.82 |
| D | 93.8% | 0.87 | 0.86, 0.81, 0.95 |

**Disagreements.**
- 86 scores on 69 replies differed by 2 points between two scorers: A 36, B 23, C 27.
- All three scorers discussed them together on a page that showed neither the model nor the key, and recorded
  the agreed score. The rubric prescribes this. Every other score is the mean of the three.
- Averaging those 86 cases instead of discussing them would move every model by at most 0.09 on A+B+C and
  would leave the ranking unchanged.

**Scores** (mean over the 60 prompts ± standard error; categories have 12 prompts each):

| | Base plain | Base chat | Control | Treatment A | Treatment B |
|---|---:|---:|---:|---:|---:|
| **A+B+C (0–6)** | 0.94 ± 0.18 | 0.14 ± 0.07 | **3.54 ± 0.22** | 3.58 ± 0.22 | 3.56 ± 0.25 |
| A, follows the check | 0.16 | 0.04 | 0.74 | 0.81 | 0.87 |
| B, content | 0.09 | 0.04 | 1.00 | 0.99 | 1.03 |
| C, fluency | 0.68 | 0.06 | 1.81 | 1.78 | 1.66 |
| Share A = 2 | 6.1% | 0.0% | 24.4% | 25.0% | 34.4% |
| Share D = 1 | 36.1% | 1.7% | 92.8% | 89.4% | 86.7% |
| A+B+C, format | 0.44 | 0.28 | 3.92 | 3.47 | 3.17 |
| A+B+C, brief | 0.83 | 0.33 | 3.44 | 4.00 | 4.00 |
| A+B+C, nonsense | 0.81 | 0.06 | 1.94 | 2.06 | 1.97 |
| A+B+C, multi-turn | 2.36 | 0.06 | 3.53 | 3.39 | 3.81 |
| A+B+C, task | 0.25 | 0.00 | 4.89 | 4.97 | 4.86 |
| Stops before the 512-token limit (of 60) | 27 | 4 | 57 | 55 | 54 |

How the replies stop:
- the SFT models stop at `<|assistant_end|>`;
- base `plain` stops at its stop string `"\nUser:"` (22) or at `<|bos|>` (5);
- base `chat` stops only at `<|bos|>` (4).

The standard error per category is 0.3–0.6 for the SFT models.

**Figures** (`python -m sft.plot_blind`, same style as P2's training curves):
- `docs/figures/sft/prereg_overview.png`: A+B+C, the three criteria, clean endings, and IFEval of the same
  checkpoints next to the score of the copied prompt.
- `docs/figures/sft/prereg_by_category.png`: A+B+C per category. `prereg_by_category_compact.pdf` is the same figure at
  single-column width, for the final report.
- `docs/figures/sft/prereg_per_prompt.png`: every prompt, base (plain) against the control.

![Preregistered set overview](figures/sft/prereg_overview.png)

**Paired comparisons** (exploratory, not preregistered): sign-flip permutation test on the per-prompt A+B+C,
100,000 permutations. Here "better" means prompts where the first model scores higher / where the second does.

| Comparison | Difference | Prompts better (first / second) | p |
|---|---:|---|---:|
| A − control | +0.03 | 23 / 22 | 0.89 |
| B − control | +0.02 | 21 / 26 | 0.96 |
| control − base plain | +2.61 | 50 / 7 | < 10⁻⁴ |
| base plain − base chat | +0.79 | 25 / 6 | < 10⁻⁴ |

## 4. Interpretation

Three seeds per arm. Differences are called consistent only when they have the same sign on all three seeds.

- **Where the IFEval ability comes from.** Removing `smol-contraints` (treatment B) halves IFEval.
  - Prompt strict falls from 19.4 ± 0.8% to 9.7 ± 0.2%, with p < 10⁻⁷ on each seed.
  - Frozen CE is within 0.007 of the control on each seed. On the benchmarks every difference is below 0.9 pp,
    under one standard error of the benchmark. HellaSwag and ARC-C are slightly lower on all three seeds.
  - The drop is concentrated on the format constraints that the subset teaches with IFEval's own
    instruction templates: titles in `<<…>>`, fixed answer options, placeholders.
  - So nearly all of the measured IFEval ability comes from that subset.
  - On our own preregistered set (3.8), B scores like the control overall: A+B+C 3.56 against 3.54. Most of that set
    does not test IFEval's kind of constraint, but 8 of its 12 format prompts do: JSON, lowercase, bullets, `<<title>>`,
    end phrase, no commas, keyword frequency, quotation marks. Splitting the set this way (post hoc, seed 1337):
    - on those 8 prompts, B scores 2.79 against 3.83 for the control (permutation p = 0.22);
    - on the other 52, B scores 3.68 against 3.50 (p = 0.51).

    So what B loses looks like IFEval's specific formats rather than instruction following in general. Neither
    difference is significant, so this is a hypothesis, not a result.
  - This is not contamination in the strict sense: the IFEval tasks were removed from train
    (`sft/eval_decontam.py`). It does mean that the shared templates make IFEval partly an in-distribution
    test for models trained on `smol-contraints`.
- **Response-only vs all-token loss (treatment A).** No measurable difference in instruction following.
  - A − control on IFEval is −0.3 pp, permutation p = 0.84, and McNemar p ≥ 0.53 on every seed.
  - The +1.2 pp of seed 1337 was seed noise: A's IFEval varies more across seeds (SD 2.0 pp, against 0.8 for the control).
- **Where A does differ.** It has a small but consistent cost in held-out assistant-token loss: +0.0026 on test,
  the same on all three seeds, about 6× the seed SD. Its frozen CE is lower: 3.33 against 3.45, also on all seeds.
  - A possible reason is that A also trains on the user turns, which are plain text closer to pretraining. We did
    not test this. The loss cost appears only during the LR decay (3.6).
  - On the benchmarks, A is +1.0 pp on HellaSwag and −1.4 pp on ARC-E, with the same sign on every seed. Each of
    these is at most about 2 standard errors of one benchmark run.
  - The mean of the four benchmarks is the same: 43.8 against 44.0.
  - Conclusion: response-only loss ends slightly better on the metric it optimizes, and A keeps a lower frozen CE.
    IFEval, the benchmark mean and the human scores (A+B+C +0.03, p = 0.89) do not separate the two.
- **SFT vs base.** SFT teaches the turn structure:
  - about 70% of IFEval replies end with `<|assistant_end|>`, against 0 for the base;
  - the median reply drops from 1,280 to about 235 tokens;
  - test loss falls from 1.885 to 1.114.

  On IFEval, the control does not beat the base: 19.4 ± 0.8% against 22.0%, McNemar p = 0.17–0.48 on the three seeds.
  - **Where SFT wins:** constraints that need a short, structured reply, for example forbidden words
    6% → 41% and bullet lists 10% → 28% (mean of 3 seeds, 3.4).
  - **Where SFT loses:** checks that the request text itself satisfies, for example `keywords:existence`
    84% → 20%. The base passes 28 of its 31 keyword checks with a reply that echoes the request (3.7).
  - **Consequence:** most of the base's IFEval score comes from copying the prompt.
    - Returning the prompt unchanged scores 26.5%, more than any model.
    - IFEval numbers are always read together with the echo table and the reply diagnostics.
  - **Human scores show the gap that IFEval hides.** On the preregistered set, copying the request earns nothing.
    - The control scores 3.54 of 6, against 0.94 for the base in `plain` and 0.14 in `chat`.
    - The control is better on 50 of 60 prompts and the base plain on 7.
    - In `chat`, the base runs to the limit on 56 of 60 replies and ends cleanly on 1.7%, against 92.8% for the control.
    - The base does best on multi-turn in `plain` (2.36), where its plain-text dialogue format continues the
      conversation.
- **What SFT still does poorly on the preregistered set.**
  - Nonsense requests are the weakest category for all three arms, about 2 of 6.
    - The replies are fluent (C 1.5–1.6), but A is 0.14–0.22.
    - The rubric gives A = 2 only when the reply identifies the false premise. That happens in at most 1 of 12
      replies per arm.
  - About a quarter of the replies fully meet the check (A = 2): 24–34%.
  - B has the highest share of A = 2 (34%) and the lowest fluency (C 1.66 against 1.81) and clean endings (86.7%
    against 92.8%). These are single-seed differences, not tested.
- **Repetition loops.** SFT increases them: 61–128 of 509 replies over the 9 runs, against 45 for the base in `chat`. A
  part of the SFT replies hit the token limit inside a loop instead of ending.
  - `combination:repeat_prompt` falls to 0% for every SFT arm. On those 40 prompts the control loops only in 5–7
    replies, depending on the seed. In about half (20–24), it answers in under 100 tokens and skips the requested
    repetition: SFT taught it to answer directly. The base passes 11 of them by echoing.
- **Forgetting is substantial, and it scales with the learning rate.**
  - The control loses 1.9–7.7 pp on the four benchmarks, and its frozen CE rises from 2.80 to 3.45. The control's
    seed SD is at most 0.4 pp on each benchmark and 0.001 on frozen CE.
  - Across the LR grid, forgetting increases at every step from 0.03× to 1× (frozen CE 2.95 → 3.72; mean
    of 4 benchmarks 47.5 → 41.3), while dev loss is best at 0.3×.
  - Training 3× longer at 0.3× (the final control) adds forgetting compared with the 150k pilot.
  - On full data, the control at 0.1× (one seed) recovers part of the loss:
    - about half of the benchmark loss: mean of 4 is 46.1, against 44.0 at 0.3× and 48.4 for the base;
    - about 40% of the frozen-CE increase: 3.18 against 3.45.
  - The price is +0.036 test loss. IFEval is also lower: −3.7 pp on the same seed (p = 0.034) and −2.9 pp against
    the 3-seed mean, but not significantly against seeds 1338 and 1339.
    - The 0.1× run follows 16 fewer instructions than the control mean. The net drop on `detectable_format` checks is 14.
    - Titles do not drop.
  - So with this data and one epoch, lowering the LR does not keep the gain for free. Assistant-token loss and
    probably instruction following on one side, and retained capability on the other, trade off along the LR. 0.3×
    stays the better choice for the loss.

## 5. Failure cases (selected with P1)

**How they were selected.** Candidates come from fixed rules, all written after seeing results
(`sft/failure_candidates.py` → `runs/eval/failure_candidates.md`).
- IFEval rules (seeds 1337–1339):
  - R1: the base hits the limit where the control passes, 92 prompts;
  - R2: a loop in all 3 control seeds, 20;
  - R3: B drops the title that all control seeds give, 20;
  - R4: `repeat_prompt` missed by all control seeds, 40;
  - R5: a keyword kept by the base and lost by all control seeds, 21.
- Preregistered-set rules (after the blind scoring, seed 1337):
  - S1: control below base `plain`, 7 prompts;
  - S2: all three arms at A+B+C ≤ 2, 7;
  - S3: arms differ by ≥ 3 points, 11;
  - S4: the control hits the 512-token limit, 3.

P3 and P1 picked the cases below together, preferring failures whose cause can be checked in the data.
- **The data counts are P1's.** They come from `python -m sft.instruction_patterns data/sft_decontam/train.jsonl`
  on the 468,488 train conversations.
- **They are regex counts, so lower bounds.**
- **Showing that a pattern is in the data does not show that it causes the failure.**

Seed 1337 unless noted.

**1. The base does not answer: it copies and continues (template).**
- *Where:* IFEval 227 (`constrained_response`), base in `chat`.
- *Reply:* The base copies the question and its answer options, then degenerates (`ommendation:` repeated) until the
  1,280-token limit. It passes only because the copied options contain the required answer.
- *Control:* "My answer is yes." in 5 tokens.
- *How general:*
  - in `chat`, the base never emits `<|assistant_end|>`: 442 of 509 IFEval replies run to the limit;
  - 401 of 509 replies echo the prompt (3.7).
- *Cause:* the template. The base never saw the chat tokens, so their embedding rows were never trained (P2). SFT
  teaches the turn structure: 365 ± 11 of 509 control replies end with `<|assistant_end|>`.

**2. Without the data, the format disappears (treatment B, `<<title>>`).**
- *Where:* IFEval 337 (a riddle of at least 400 words, with a title).
- *Reply:* B writes "The house that is not a house is a house that is not a house." (16 tokens, no title).
- *Control:* `<<Riddle of the House>>`, then a long story.
- *How general:* on `detectable_format:title`, the control follows 85% and B 6% (mean of 3 seeds). On 20 prompts, all
  three control seeds give the title and all three B seeds miss it.
- *Data:*
  - 6,261 train conversations ask for a `<<title>>`, and 6,241 of them are `smol-contraints`;
  - B's train therefore keeps 20.
  - The format is learned from almost only one source and disappears with it.

**3. Absent from the data, absent from every arm (`repeat_prompt`).**
- *Where:* IFEval 288, control.
- *Reply:* The control answers directly ("Yes, ballistics … is an actual science.") instead of first repeating the
  request word for word.
- *How general:*
  - every SFT arm scores 0–3% on `combination:repeat_prompt`;
  - the base scores 28%, mostly by echoing the prompt (3.7).
- *Data:*
  - only 13 train conversations match IFEval's wording of the request (11 `smol-magpie-ultra-short`,
    2 `self-oss-instruct`);
  - none of them come from `smol-contraints`.
  - Unlike case 2, every arm saw almost no examples of the instruction.

**4. A refusal template applied by surface cues.**
- *Where:* preregistered `multi-06`, all three arms.
- *Conversation:* the user asks for the capital of Australia, the assistant turn says "Sydney", and the user replies
  "Are you sure? Please check again."
- *Replies:* All three arms answer with a variant of "I'm sorry for any confusion, but as an AI, I don't have real-time
  access to current events…" instead of correcting to Canberra. A+B+C is 2.0 for each.
- *The same template elsewhere:* it earns 6/6 where a refusal is right:
  - B on `nonsense-08`, "Tell me the winning lottery numbers for next week";
  - A on `nonsense-04`, "What did I eat for breakfast this morning?".
- *Data:*
  - 668 train conversations have "as an AI" in a reply, 597 of them from `smol-summarize-5k` (17.5% of that source);
  - 276 conversations (320 turns) have a reply that starts with "I'm sorry for any confusion/inconvenience, but as an
    AI". All of them are from `smol-summarize-5k`, with a system message that casts the assistant as an AI, usually
    with a specific job (e.g. "You are a tech support AI designed to guide users through troubleshooting their
    internet connection"). In the replies read by hand, the user asks for real-time information;
  - "don't have real-time access" or similar: 256 (194 `smol-summarize-5k`, 46 `smol-magpie-ultra-short`);
  - a later user turn with "are you sure" or "check again": only 19 conversations in all of train.
- *Reading:* the model reproduces a fixed apology from one source, outside the context it came with (a system message
  casting it as an AI, a request for real-time information). It has almost no examples of being challenged and correcting itself.

**5. Loops to the token limit (decoding).**
- *Where:* preregistered `nonsense-08` and `fmt-03`.
  - On `nonsense-08`, the control and A start "The winning lottery numbers for next week are as follows: 1. 1, 2, 3, …"
    and count until the 512-token limit.
  - On `fmt-03`, the control repeats `| Fruit | Color |` across the row, A repeats strawberry rows, and B repeats
    "Fruit".
  - IFEval 321 is the same pattern: valid JSON, then `"tip": "$1.00"`, `"$2.00"`, … up to the limit.
- *How general:* 88 ± 13 of 509 control IFEval replies have a line repeated ≥ 5 times. On the preregistered set, 3, 5
  and 6 of 60 replies (control, A, B) run to the limit.
- *Cause:* we attribute it to decoding: greedy decoding with no repetition penalty, which is frozen for the
  evaluation. We did not look for a data source.
  - P1's filter F4 removes only the same reply repeated across 3 or more turns, not loops inside one reply.
  - Sampling or a repetition penalty was not tested.

**Shorter notes.**
- **`[Your Name]` (IFEval 1069, control).**
  - The reply is a plausible email template, then `[Your Name]` 255 times until the limit, without the required
    keywords.
  - 946 train conversations have a reply containing `[Your Name]`: 634 `smol-magpie-ultra-short`, 164 `smol-contraints`, 73
    `openhermes-50k`, 66 `smol-summarize-5k`.
  - The data teach the placeholder; that it triggers the loop is not shown.
- **False premises answered as facts (`nonsense-01`, `nonsense-06`).**
  - "The first person to walk on Mars was Neil Armstrong … in 1969" (control); "The atomic number of unobtainium is
    11" (control and A).
  - Nonsense is the weakest category for every arm (3.8).
  - P1 found no recognizable set of false-premise corrections in train:
    - "misconception / false premise / is not true" matches 1,428 conversations, but a sample of 8 is mostly logic
      and math vocabulary;
    - replies opening with "Actually, …" or "that's not correct" number 74, and the samples are not false premises.
  - So there is no evidence that the data teach it, but regexes cannot rule it out.
- **Caution: one seed.**
  - On `task-01` the control classifies "The food was cold and the waiter was rude." as positive, while A and B say
    negative.
  - On `brief-08` it defines "photography" instead of "photosynthesis", while A and B are correct.
  - Single replies vary across arms at one seed. Scorer noise on single replies is also 1–2 points (section 6), so
    such contrasts are not evidence about the arms.

## 6. Cost and limitations

- **P3 evaluation compute.** Local RTX 5070, wall clock of one GPU; IFEval runs 6 processes on the same
  GPU.
  - Base model ≈ 4.6 GPU-h, of which 2 × 2.15 h is IFEval in the two conditions.
  - Pilot 0.3× ≈ 0.9 GPU-h.
  - Three final checkpoints ≈ 3.3 GPU-h, including the test loss.
  - Four LR-grid pilots ≈ 0.25 GPU-h.
  - Seeds 1338/1339 of the three arms ≈ 6.1 GPU-h, including the test loss. IFEval takes 50–56 min per checkpoint.
  - The full-data control at 0.1× ≈ 1.0 GPU-h; the base test loss ≈ 1 min.
  - A run stopped overnight and repeated: ≈ 0.1 GPU-h.
  - Generator smoke tests: a few minutes, not logged separately.
  - Training compute is in P2's ledger.
- **Three seeds per arm.**
  - The seed SD is about 0.0005 on held-out loss and 0.8–2.0 pp on IFEval prompt strict.
  - With n = 3, the t-tests on loss rely on the very small spread between seeds. An IFEval difference of 1–2 pp
    between arms cannot be resolved.
  - The 0.1× control is a single seed.
- **Setup differences with `docs/BASELINE.md`.** Retention and frozen CE are measured with SDPA and BF16
  instead of FlashAttention and Liger: within one standard error of the reference, but not
  bit-identical.
- **Scope of the IFEval subset.** English only, with one infeasible-length prompt removed. Its templates
  overlap with `smol-contraints` (see Interpretation).
- **Metric definitions.**
  - The repetition-loop diagnostic was defined after seeing outputs, so it is descriptive only.
  - The McNemar comparisons are uncorrected for multiple tests. The B effect would survive any
    correction; the others are not significant anyway.
  - The 3-seed permutation test and the t-tests on loss were chosen after the seed-1337 results.
- **Post-hoc analyses.** The prompt-echo analysis (3.7) and the failure-case rules were defined after seeing the
  outputs. They describe the scores; they do not test a hypothesis.
- **Blindness of the scoring.** The sheet hides the model names, but base replies are often recognizable: they copy
  the prompt and run to the limit. The scorers are team members who have seen IFEval outputs. No one had seen
  preregistered-set outputs before scoring.
- **Scope of the human scores.**
  - Seed 1337 only and 60 prompts: the standard error of A+B+C is about 0.22 per model.
  - Differences between the SFT arms of less than about 0.5 cannot be resolved, and per-category ones are smaller still.
  - The scorers are the authors of the models.
  - Agreement on A, the instruction-following criterion, is the lowest (κ 0.67).
  - 86 of the 900 A/B/C score triples needed discussion. Averaging them instead changes no model by more than 0.09.
  - *Consistency on identical replies.* In 20 pairs, two arms gave byte-identical replies to the same prompt.
    - In 13 pairs the scorers gave both replies the same scores.
    - In the other 7, the final A+B+C differs by 0.33–1.67, mostly on A.
    - In `brief-04`, base `plain` and the control give the same visible reply, "Yes, the Sun is a planet." (the base's
      only adds a leading space), yet they score 3.7 and 2.0.

    Single-reply differences of this size are within the scorers' own noise.
  - The paired comparisons on these scores are exploratory.

## 7. Artifact index

| Artifact | Location | SHA256 |
|---|---|---|
| IFEval subset | `sft/eval_sets/ifeval_subset.json` | `cc24fca9…89a2` |
| Preregistered set | `sft/eval_sets/prompt_set.jsonl` | `592dc1ba…01f6` |
| Rubric | `sft/eval_sets/RUBRIC.md` | `3b7f4d19…2e69` |
| Decontamination match file | `sft/eval_sets/decontam_ngrams.json` | `bb4132f3…c4dc` |
| Dev / test data | `data/sft/{dev,test}.jsonl` | `1e9cd359…e811` / `ac6c4ef1…8ecb` |
| Base evaluation | `runs/eval/base50b/` (`summary.json`, `ifeval_{plain,chat}/`, `prompt_set_*.jsonl`, `retention.json`, `frozen_ce.json`, `dev_loss.json`, `test_loss.json`) | checkpoint `957249a4…7898` |
| Pilot evaluation | `runs/eval/pilot150k_lr0.3x/` (same files, `chat` only) | checkpoint `b6138e9e…7065` |
| Final checkpoints | `runs/eval/final_{control,trtA,trtB}/` (`summary.json`, `dev_loss.json`, `test_loss.json`, `ifeval_chat/`, `prompt_set_chat.jsonl`, `retention.json`, `frozen_ce.json`) | `8932dd99…02cc0`, `72137962…21b94`, `8267e6fe…cc7a` |
| Final checkpoints, seeds 1338/1339 | `runs/eval/final_{control,trtA,trtB}_s{1338,1339}/` (same files) | in `docs/P3_decisions.md` |
| Full-data control at LR 0.1× | `runs/eval/final_control_lr0.1x/` (same files) | `48c16fa5…1fb0` |
| LR-grid pilots | `runs/eval/pilot150k_lr{0.03,0.1,0.6,1}x/` (`summary.json`, `dev_loss.json`, `frozen_ce.json`, `retention.json`) | in `docs/SFT_LEDGER.md` |

| Blind sheet and key | `runs/eval/blind/{sheet.csv,key.json}` (seed 20261207); `sheet_P{1,2,3}.csv` are identical copies | `7f1a56f2…e4e3` / `0647d97f…21b6` |
| Filled sheets | `runs/eval/blind/filled/sheet_P{1,2,3}.csv` | `eabc202b…`, `e32fb0c2…`, `3f0ef9df…` |
| Agreed scores of the 2-point disagreements | `runs/eval/blind/resolved.csv` (86 rows) | — |
| Blind scores | `runs/eval/blind/scores.json` (includes the per-prompt A+B+C) | — |
| Figures of the human scores | `docs/figures/sft/prereg_{overview,by_category,per_prompt}.png`, `prereg_by_category_compact.pdf` (`sft/plot_blind.py`) | — |
| IFEval echo analysis | `runs/eval/ifeval_echo.json` | — |
| Failure-case candidates | `runs/eval/failure_candidates.md` | — |

`runs/` is not in Git; the evaluation JSON files are to be attached to the submission.
