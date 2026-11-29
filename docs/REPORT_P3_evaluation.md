# Evaluation and results (Track E) – draft, P3

Draft of the evaluation part of the team report (`templates/REPORT.md`): the protocol goes into
*Method* and *Reproduction*, the tables into *Results*, the analysis into *Interpretation* and
*Cost and limitations*. Status on 2026-11-29:
- protocol frozen;
- base model, the three final checkpoints (dev and test) and the LR-grid pilots evaluated;
- the preregistered set is not scored yet (blind scoring pending);
- seeds 1338/1339 and a full-data control at LR 0.1× are still training (P2).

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
- **Unit tests.** `tests/test_eval_assistant_loss.py`, `test_chat_generate.py`, `test_eval_decontam.py`
  and `test_eval_checkpoint.py` (18 tests). They cover:
  - shifted assistant-only targets;
  - padding invariance;
  - token-weighted mean;
  - KV cache equal to a full forward beyond the local window;
  - decontamination matching;
  - the SHA256 guard.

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

Chat inference, the same generator as in the evaluation:
`python sft/chat_generate.py --checkpoint <ckpt.pt> --prompt "..."`.

Environment: Windows 11, RTX 5070 (sm_120), Python 3.12.10, torch 2.8.0+cu128,
lm-evaluation-harness `d6de8164` (editable install), datasets 5.0.1, langdetect 1.0.9,
immutabledict 4.3.1, nltk 3.10.4.

## 3. Results

All SFT numbers are single runs with seed 1337 and greedy decoding. ± is the harness's standard error.
Base and SFT are measured under the same P3 setup.

### 3.1 Main table

Arms (P2, `docs/SFT_LEDGER.md`): **control** = response-only loss on `data/sft_decontam`; **treatment A** =
loss on all tokens; **treatment B** = control recipe without `smol-contraints` in train. All three: full data,
1 epoch, LR 0.3×. The base model is shown under both prompting conditions; SFT checkpoints use `chat`.

| Metric | Base plain | Base chat | Control | Treatment A | Treatment B |
|---|---:|---:|---:|---:|---:|
| **Test assistant-token loss** | not run | | **1.1142** | 1.1168 | 1.1204 |
| Dev assistant-token loss | 1.8879 | | 1.1176 | 1.1198 | 1.1262 |
| IFEval prompt-level strict | 22.40% | 22.00% | 20.24% | 21.41% | 9.82% |
| IFEval instruction-level strict | 34.53% | 34.65% | 31.71% | 34.27% | 19.18% |
| IFEval prompt-level loose | 24.36% | 24.17% | 21.81% | 23.58% | 11.20% |
| IFEval instruction-level loose | 36.45% | 36.83% | 33.89% | 35.81% | 21.48% |
| Preregistered set, mean A+B+C (0–6) | pending (blind) | pending (blind) | pending | pending | pending |
| Preregistered set, share D = 1 | pending (blind) | pending (blind) | pending | pending | pending |
| HellaSwag `acc_norm` (± 0.48) | 39.29% | | 35.91% | 36.71% | 35.79% |
| PIQA `acc` (± 1.1) | 67.74% | | 63.55% | 63.17% | 63.06% |
| ARC-Easy `acc` (± 1.0) | 58.33% | | 50.55% | 49.24% | 50.51% |
| ARC-Challenge `acc_norm` (± 1.3) | 28.07% | | 25.94% | 26.45% | 25.60% |
| Frozen CE | 2.7998 | | 3.4519 | 3.3315 | 3.4489 |

Loss and multiple-choice metrics do not depend on the prompting condition, so the base has one value for
them. Treatment B's loss is not a neutral comparison: dev and test contain `smol-contraints` conversations,
which B never trained on.

### 3.2 Paired comparison on IFEval

Exact two-sided McNemar test on the 509 paired prompt-level strict outcomes. It was announced in the earlier
draft, before the final results; three comparisons, no correction for multiple tests.

| Comparison | Only the first passes | Only the second passes | p |
|---|---:|---:|---:|
| control vs base (chat) | 60 | 69 | 0.48 |
| control vs treatment A | 29 | 35 | 0.53 |
| control vs treatment B | 66 | 13 | 1.1 × 10⁻⁹ |

### 3.3 Reply diagnostics

| | Base plain | Base chat | Control | Treatment A | Treatment B |
|---|---:|---:|---:|---:|---:|
| IFEval: stops at `<\|assistant_end\|>` (of 509) | — | 0 | 352 | 330 | 362 |
| IFEval: hits the 1,280-token limit | 422 | 442 | 157 | 179 | 147 |
| IFEval: median reply length (tokens) | 1,280 | 1,280 | 245 | 287 | 184 |
| IFEval: replies with a line repeated ≥ 5× | 258 | 45 | 102 | 128 | 89 |
| Preregistered set: stops at `<\|assistant_end\|>` (of 60) | — | 0 | 57 | 55 | 54 |

### 3.4 IFEval by instruction type

Strict instruction accuracy, selected types. The full tables are in each `results.json`.

| Type | n | Base chat | Control | Treatment A | Treatment B |
|---|---:|---:|---:|---:|---:|
| `detectable_format:title` | 35 | 86% | 83% | 94% | 6% |
| `detectable_format:constrained_response` | 10 | 30% | 70% | 100% | 10% |
| `detectable_content:number_placeholders` | 25 | 44% | 48% | 36% | 0% |
| `detectable_format:multiple_sections` | 14 | 21% | 29% | 71% | 14% |
| `detectable_format:number_bullet_lists` | 31 | 10% | 29% | 35% | 6% |
| `keywords:forbidden_words` | 49 | 6% | 37% | 35% | 37% |
| `keywords:existence` | 37 | 84% | 19% | 30% | 19% |
| `combination:repeat_prompt` | 40 | 28% | 0% | 0% | 2% |

### 3.5 Forgetting vs learning rate (pilots)

LR-grid pilots of P2: 150k conversations of `data/sft` (not decontaminated), 1 epoch, seed 1337. Only loss,
frozen CE and retention were measured, not IFEval.

| Checkpoint | Dev loss | Frozen CE | HellaSwag | PIQA | ARC-E | ARC-C | Mean of 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 1.8879 | 2.7998 | 39.29 | 67.74 | 58.33 | 28.07 | 48.36 |
| pilot 0.03× | 1.3458 | 2.9540 | 39.35 | 66.87 | 55.60 | 28.33 | 47.54 |
| pilot 0.1× | 1.2538 | 3.0677 | 38.67 | 66.16 | 55.51 | 26.19 | 46.63 |
| pilot 0.3× | 1.2106 | 3.2901 | 36.59 | 64.64 | 53.11 | 26.62 | 45.24 |
| pilot 0.6× | 1.2240 | 3.5226 | 34.53 | 61.97 | 49.24 | 26.19 | 42.99 |
| pilot 1× | 1.2575 | 3.7231 | 32.68 | 61.32 | 46.04 | 25.26 | 41.32 |
| final control (full data, 0.3×) | 1.1176 | 3.4519 | 35.91 | 63.55 | 50.55 | 25.94 | 43.99 |

## 4. Interpretation

Single seed per arm. Seeds 1338/1339 are training, so the claims below are preliminary.

- **Where the IFEval ability comes from.** Removing `smol-contraints` (treatment B) halves IFEval: prompt
  strict 20.2% → 9.8%, p ≈ 10⁻⁹. Loss, retention and frozen CE stay at the control's level.
  - The drop is concentrated on the format constraints that the subset teaches with IFEval's own
    instruction templates: titles in `<<…>>`, fixed answer options, placeholders.
  - So nearly all of the measured IFEval ability comes from that subset.
  - This is not contamination in the strict sense: the IFEval tasks were removed from train
    (`sft/eval_decontam.py`). It does mean that the shared templates make IFEval partly an in-distribution
    test for models trained on `smol-contraints`.
- **Response-only vs all-token loss (treatment A).** No measurable difference in instruction following
  (+1.2 pp, p = 0.53).
  - A has slightly higher dev and test loss (+0.002–0.003) and lower frozen CE (3.33 vs 3.45). This is
    consistent with A also learning to predict the user turns, which are plain text closer to pretraining.
  - Benchmark differences with the control are within about one standard error.
- **SFT vs base.** SFT teaches the turn structure:
  - about 2/3 of IFEval replies end with `<|assistant_end|>`, against 0 for the base;
  - the median reply drops from 1,280 to 245 tokens;
  - dev loss falls from 1.89 to 1.12.

  On IFEval, the control does not beat the base (20.2% vs 22.0%, p = 0.48).
  - **Where SFT wins:** constraints that need a short, structured reply, for example forbidden words
    6% → 37% and bullet lists 10% → 29%.
  - **Where SFT loses:** checks that a 1,280-token reply passes by chance, for example
    `keywords:existence` 84% → 19%.
  - **Consequence:** the base's score is partly a length artefact, so IFEval numbers are always read
    together with the reply diagnostics.
- **Repetition loops.** SFT increases them: 102–128 of 509 replies, against 45 for the base in `chat`. A
  part of the SFT replies hit the token limit inside a loop instead of ending.
  - `combination:repeat_prompt` falls to 0% for every SFT arm: instead of repeating the request, the model
    repeats a fragment in a loop.
- **Forgetting is substantial, and it scales with the learning rate.**
  - The control loses 2.1–7.8 pp on the four benchmarks, and its frozen CE rises from 2.80 to 3.45.
  - Across the LR grid, forgetting increases at every step from 0.03× to 1× (frozen CE 2.95 → 3.72; mean
    of 4 benchmarks 47.5 → 41.3), while dev loss is best at 0.3×.
  - Training 3× longer at 0.3× (the final control) adds forgetting compared with the 150k pilot.
  - There is therefore a trade-off between assistant-token loss and retained capability. P2's full-data
    control at 0.1× tests whether a lower LR keeps most of the gain.

## 5. Failure cases (collected with P1)

From IFEval only, so far. Preregistered-set outputs are not quoted here until the blind scoring is
done, so the scorers are not unblinded.

| Model | Item | What happens |
|---|---|---|
| Base, chat | most prompts | Never emits `<\|assistant_end\|>`; continues until the token limit (442/509) |
| Pilot 0.3× | IFEval 1561 (`repeat_prompt`, `title`) | Instead of repeating the request, outputs `<<new fashion company>>` in a loop until the limit |
| Pilot 0.3× | IFEval 1531 (`keywords:existence`, HTML) | Valid HTML start, then nested `<script>` tags in a loop; keywords never used |
| Pilot 0.3× | IFEval 1379 (6 highlights, limerick) | One highlighted line instead of a limerick; stops early |
| Final checkpoints | to be selected with P1 | Candidates: loops in the control and in A; B ignoring the `<<title>>` format |

## 6. Cost and limitations

- **P3 evaluation compute.** Local RTX 5070, wall clock of one GPU; IFEval runs 6 processes on the same
  GPU.
  - Base model ≈ 4.6 GPU-h, of which 2 × 2.15 h is IFEval in the two conditions.
  - Pilot 0.3× ≈ 0.9 GPU-h.
  - Three final checkpoints ≈ 3.3 GPU-h, including the test loss.
  - Four LR-grid pilots ≈ 0.25 GPU-h.
  - Generator smoke tests: a few minutes, not logged separately.
  - Training compute is in P2's ledger.
- **One seed per arm.** Arm differences below a few pp on IFEval, or below ~0.005 in loss, are not
  evidence until seeds 1338/1339 are in.
- **Setup differences with `docs/BASELINE.md`.** Retention and frozen CE are measured with SDPA and BF16
  instead of FlashAttention and Liger: within one standard error of the reference, but not
  bit-identical.
- **Scope of the IFEval subset.** English only, with one infeasible-length prompt removed. Its templates
  overlap with `smol-contraints` (see Interpretation).
- **Metric definitions.**
  - The repetition-loop diagnostic was defined after seeing outputs, so it is descriptive only.
  - The McNemar comparisons are uncorrected for multiple tests. The B effect would survive any
    correction; the others are not significant anyway.
- **Not done yet.**
  - The preregistered set is not scored.
  - The base model's test loss was not run. It is not needed for the arm comparison, but it is cheap
    (≈ 1 min).

## 7. Artifact index

| Artifact | Location | SHA256 |
|---|---|---|
| IFEval subset | `sft/eval_sets/ifeval_subset.json` | `cc24fca9…89a2` |
| Preregistered set | `sft/eval_sets/prompt_set.jsonl` | `592dc1ba…01f6` |
| Rubric | `sft/eval_sets/RUBRIC.md` | `3b7f4d19…2e69` |
| Decontamination match file | `sft/eval_sets/decontam_ngrams.json` | `bb4132f3…c4dc` |
| Dev / test data | `data/sft/{dev,test}.jsonl` | `1e9cd359…e811` / `ac6c4ef1…8ecb` |
| Base evaluation | `runs/eval/base50b/` (`summary.json`, `ifeval_{plain,chat}/`, `prompt_set_*.jsonl`, `retention.json`, `frozen_ce.json`, `dev_loss.json`) | checkpoint `957249a4…7898` |
| Pilot evaluation | `runs/eval/pilot150k_lr0.3x/` (same files, `chat` only) | checkpoint `b6138e9e…7065` |
| Final checkpoints | `runs/eval/final_{control,trtA,trtB}/` (`summary.json`, `dev_loss.json`, `test_loss.json`, `ifeval_chat/`, `prompt_set_chat.jsonl`, `retention.json`, `frozen_ce.json`) | `8932dd99…02cc0`, `72137962…21b94`, `8267e6fe…cc7a` |
| LR-grid pilots | `runs/eval/pilot150k_lr{0.03,0.1,0.6,1}x/` (`summary.json`, `dev_loss.json`, `frozen_ce.json`, `retention.json`) | in `docs/SFT_LEDGER.md` |

`runs/` is not in Git; the evaluation JSON files are to be attached to the submission.
