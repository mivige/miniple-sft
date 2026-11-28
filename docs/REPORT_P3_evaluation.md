# Evaluation and results (Track E) – draft, P3

Draft of the evaluation part of the team report (`templates/REPORT.md`): the protocol goes into
*Method* and *Reproduction*, the tables into *Results*, the analysis into *Interpretation* and
*Cost and limitations*. Status on 2026-11-28: protocol frozen, base model complete, P2 pilot
evaluated on dev; control and treatments not trained yet (cells marked "pending"). Source of
every number: `docs/P3_decisions.md` and the JSON files under `runs/eval/`.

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
- **Train counts.** Pending: P1's filtered data and the number of conversations removed.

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

### 3.1 Main table

Base model under both conditions; SFT checkpoints `chat`. Pilot = P2's `pilot150k_lr0.3x` (150k
conversations, 1 epoch), dev only, not a final model.

| Metric | Base plain | Base chat | Pilot (dev) | Control | Treatment A | Treatment B |
|---|---:|---:|---:|---:|---:|---:|
| Dev assistant-token loss | 1.8879 (no prompt condition) | | 1.2106 | pending | pending | pending |
| Test assistant-token loss | — | | — | pending | pending | pending |
| IFEval prompt-level strict | 22.40% | 22.00% | 16.50% | pending | pending | pending |
| IFEval instruction-level strict | 34.53% | 34.65% | 27.37% | pending | pending | pending |
| IFEval prompt-level loose | 24.36% | 24.17% | 17.88% | pending | pending | pending |
| IFEval instruction-level loose | 36.45% | 36.83% | 29.80% | pending | pending | pending |
| Preregistered set, mean A+B+C (0–6) | pending (blind) | pending (blind) | — | pending | pending | pending |
| Preregistered set, share D = 1 | pending (blind) | pending (blind) | — | pending | pending | pending |
| HellaSwag `acc_norm` | 39.29% (± 0.49) | | 36.59% (± 0.48) | pending | pending | pending |
| PIQA `acc` | 67.74% (± 1.09) | | 64.64% (± 1.12) | pending | pending | pending |
| ARC-Easy `acc` | 58.33% (± 1.01) | | 53.11% (± 1.02) | pending | pending | pending |
| ARC-Challenge `acc_norm` | 28.07% (± 1.31) | | 26.62% (± 1.29) | pending | pending | pending |
| Frozen CE | 2.7998 | | 3.2901 | pending | pending | pending |

The dev loss and the multiple-choice metrics do not depend on the prompting condition, so the base has
one value. ± is the harness's standard error. All values are single runs (seed 1337 for training,
greedy decoding).

### 3.2 Reply diagnostics (IFEval, 509 replies)

| | Base plain | Base chat | Pilot (dev) | Control | Treatment A | Treatment B |
|---|---:|---:|---:|---:|---:|---:|
| Stops at `<\|assistant_end\|>` | — | 0 | 388 | pending | pending | pending |
| Hits the 1,280-token limit | 422 | 442 | 121 | pending | pending | pending |
| Median reply length (tokens) | 1,280 | 1,280 | 161 | pending | pending | pending |
| Replies with a line repeated ≥ 5× | 258 | 45 | 73 | pending | pending | pending |

The remaining stops are `<|bos|>`: 63 base plain, 67 base chat. Base plain also stops at `"\nUser:"` in 24
replies.

### 3.3 IFEval by instruction type

Base chat → pilot, strict instruction accuracy. Largest changes; full table in each `results.json`:

| Type | n | Base chat | Pilot |
|---|---:|---:|---:|
| `keywords:existence` | 37 | 84% | 27% |
| `combination:two_responses` | 21 | 38% | 0% |
| `combination:repeat_prompt` | 40 | 28% | 0% |
| `detectable_format:number_highlighted_sections` | 48 | 54% | 25% |
| `detectable_format:number_bullet_lists` | 31 | 10% | 42% |
| `detectable_format:constrained_response` | 10 | 30% | 60% |
| `keywords:forbidden_words` | 49 | 6% | 27% |
| `startend:end_checker` | 26 | 4% | 15% |

## 4. Interpretation (preliminary: base vs pilot only)

To be rewritten with the final checkpoints.

- **SFT teaches the turn structure.** The pilot ends 388/509 IFEval replies with `<|assistant_end|>`,
  against 0/509 for the base. The median reply falls from 1,280 to 161 tokens. Dev loss falls from 1.888
  to 1.211.
- **The base model's IFEval score is partly a length artefact.** It writes the full 1,280 tokens in most
  replies, which passes inclusion checks by chance, for example `keywords:existence` 84% → 27%. On
  constraints that need a short, structured reply, the pilot does better. A lower IFEval score for the
  SFT model is therefore not, by itself, worse instruction following. IFEval is always reported with
  the stop reasons and reply lengths.
- **Repetition loops** are present in both models: 45/509 replies for the base in `chat`, 73/509 for
  the pilot. In the pilot they appear inside replies that should be short, for example repeating
  `<<name>>` instead of the request: `repeat_prompt` 28% → 0%.
- **Forgetting.** For the pilot:
  - frozen CE rises by 0.49;
  - HellaSwag, PIQA and ARC-E drop by 2.8–5.6 standard errors;
  - ARC-C drops by about one standard error, which is within noise.
  The cause (LR, number of updates, no pretraining data in the mix) was not tested.
- **Statistical caution.** Single seed and greedy decoding. For IFEval, 509 prompts give a standard
  error of about 1.8 pp at 20% accuracy, so differences of 2–3 pp between final checkpoints are not
  conclusive without a paired test. Planned: McNemar on the paired prompt-level outcomes.

## 5. Failure cases (collected with P1)

From IFEval only, so far. Preregistered-set outputs are not quoted here until the blind scoring is
done, so the scorers are not unblinded.

| Model | Item | What happens |
|---|---|---|
| Base, chat | most prompts | Never emits `<\|assistant_end\|>`; continues until the token limit (442/509) |
| Pilot | IFEval 1561 (`repeat_prompt`, `title`) | Instead of repeating the request, outputs `<<new fashion company>>` in a loop until the limit |
| Pilot | IFEval 1531 (`keywords:existence`, HTML) | Valid HTML start, then nested `<script>` tags in a loop; keywords never used |
| Pilot | IFEval 1379 (6 highlights, limerick) | One highlighted line instead of a limerick; stops early |
| Pending | Final checkpoints | To be selected after the final runs |

## 6. Cost and limitations

- **P3 evaluation compute** (local RTX 5070, wall clock of one GPU; IFEval runs 6 processes on the same
  GPU):
  - base model: ≈ 4.6 GPU-h, of which 2 × 2.15 h is IFEval in the two conditions;
  - pilot: ≈ 0.9 GPU-h;
  - generator smoke tests: a few minutes, not logged separately.
  Training compute is in P2's ledger.
- **Setup differences.** Retention and frozen CE are measured with SDPA and BF16 instead of
  FlashAttention and Liger: within one standard error of `docs/BASELINE.md`, but not bit-identical.
- **Scope of the IFEval subset.** English only, with one infeasible-length prompt removed. Results do
  not cover multilingual instructions.
- **Unscored and unchecked items.**
  - The repetition-loop diagnostic was defined after seeing outputs, so it is descriptive only.
  - The preregistered set has no scores yet.
  - The decontamination of the final train data is not yet reported.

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

`runs/` is not in Git; the evaluation JSON files are to be attached to the submission.
