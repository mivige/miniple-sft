# MiniPLE, Track E: teaching a small base model to follow instructions

**Team Plasma**, Sapienza University of Rome: Riccardo Lupo (P1, chat template and data), Michele Vincenzo Gentile
(P2, training), Francesco Moglianetti (P3, evaluation).

We fine-tuned all 146.5M parameters of a small pretrained language model into a chat assistant, and measured, with
three seeds per arm, what supervised fine-tuning (SFT) changes, which loss mask to use, and where the measured
instruction-following ability comes from.

**Report:** [`report/`](report/) (2 pages, course template; build with `latexmk -pdf main.tex`).

## The challenge

This repository is our solution to the **MiniPLE challenge**, a course project on making measurable improvements to
a small language model. The starting point is the public handout
[spindro/miniple-challenge](https://github.com/spindro/miniple-challenge) (source release v1.0.2): a
**146,496,016-parameter decoder** (per-layer embeddings, attention sinks, Muon optimizer), its pretraining code, a
frozen tokenizer and validation set, and two reference checkpoints pretrained on about 3B and 50B tokens of
Ultra-FineWeb web text (with synthetic QA and multi-style text from Ultra-FineWeb-L3 in the last phase). The
tokenizer has chat tokens, but the base model never saw a chat format. All experiments must stay within ±10% of that parameter count.

The handout offered six tracks: A–D (better pretraining from scratch: quality, token efficiency, speed, data
mixture), **E (instruction-tune the 50B base model)** and F (an Italian model). We chose **Track E**. Its brief:
build an SFT pipeline with a documented chat template and response masks, train from the pretrained *weights* with a
fresh optimizer, keep a fixed dev split for decisions and an untouched test split, and evaluate held-out assistant
loss, a frozen IFEval subset, a preregistered prompt set scored with a rubric, and retention on the four original
multiple-choice benchmarks, against the unmodified base model.

The base model (50B tokens; pretraining curves from the handout, full-vocabulary validation CE 2.7997 at the end):

![Pretraining curves of the 50B base model](baselines/50b/losses.png)

## What we did

| Step | Owner | What | Details |
|---|---|---|---|
| Chat template | P1 | 5 special tokens already in the tokenizer; loss only on the assistant reply and its end-of-turn token | [`sft/chat_template.py`](sft/chat_template.py), [`docs/REPORT_P1_data.md`](docs/REPORT_P1_data.md) §1 |
| Data | P1 | smol-smoltalk (pinned revision), filtered, near-duplicates grouped across splits, decontaminated against the benchmarks and our evaluation sets: 468,488 train / 2,000 dev / 2,000 test conversations | [`sft/prepare_sft_data.py`](sft/prepare_sft_data.py), [`docs/REPORT_P1_data.md`](docs/REPORT_P1_data.md) |
| Trainer | P2 | Full fine-tuning, MuonAdamW, warmup-stable-decay schedule, FP16 on Turing GPUs, auto-resume on SLURM; CPU correctness tests before any GPU run | [`sft_train.py`](sft_train.py), [`docs/SFT_TRAINER.md`](docs/SFT_TRAINER.md), [`docs/REPORT_P2_training.md`](docs/REPORT_P2_training.md) |
| Pilots | P2 | Learning rate and epochs chosen on dev only: 0.3× the pretraining peak, 1 epoch | [`docs/SFT_LEDGER.md`](docs/SFT_LEDGER.md) |
| Final runs | P2 | 3 arms × 3 seeds: **control** (reply-only loss), **A** (loss on all tokens), **B** (without the IFEval-style subset `smol-contraints`); plus a control at 0.1× LR as a forgetting probe | [`docs/SFT_LEDGER.md`](docs/SFT_LEDGER.md) |
| Evaluation | P3 | Independent evaluator, IFEval subset with the official verifier, 60-prompt preregistered set scored blind by all three of us, retention benchmarks | [`sft/eval_checkpoint.py`](sft/eval_checkpoint.py), [`docs/REPORT_P3_evaluation.md`](docs/REPORT_P3_evaluation.md) |

## Results

SFT columns: mean ± SD over 3 seeds. Human score and clean endings: seed 1337, ± SE over 60 prompts. Base: plain
prompt / chat template where they differ.

| | Base | Control | A: all-token loss | B: no `smol-contraints` |
|---|---:|---:|---:|---:|
| Test assistant-token loss ↓ | 1.885 | **1.1139 ± 0.0004** | 1.1164 ± 0.0004 | 1.1206 ± 0.0005 |
| IFEval prompt-level strict | **22.4** / 22.0% | 19.4 ± 0.8% | 19.2 ± 2.0% | 9.7 ± 0.2% |
| IFEval instruction-level strict | 34.5 / **34.7**% | 31.5 ± 0.6% | 32.1 ± 2.7% | 19.4 ± 1.2% |
| Blind human score A+B+C (0–6) | 0.94 / 0.14 | 3.54 ± 0.22 | **3.58 ± 0.22** | 3.56 ± 0.25 |
| Replies that end cleanly | 36 / 2% | **93%** | 89% | 87% |
| Retention (mean of 4 benchmarks) | **48.4%** | 44.0 ± 0.1% | 43.8 ± 0.1% | 43.9 ± 0.2% |
| Frozen validation CE ↓ | **2.800** | 3.453 ± 0.001 | 3.333 ± 0.004 | 3.450 ± 0.004 |

What the evidence supports:
- **SFT turns the base into an assistant.** The base, given the chat template, never ends its turn. After SFT, 93%
  of replies end cleanly, and blind human scores rise from 0.94 to 3.54 of 6 (better on 50 of 60 prompts).
- **IFEval hides this gain.** The control does not beat the base on IFEval (19.4% vs 22.0%, not significant), and
  returning the prompt itself as the reply scores 26.5%, more than any model: the base passes mostly by copying.
- **Most of the IFEval score comes from one data source.** Without `smol-contraints` (7% of the conversations),
  IFEval halves on every seed, but the human score is unchanged: the subset teaches IFEval's templates.
- **The loss mask does not matter for instruction following.** Loss on all tokens gives the same IFEval and human
  scores, a slightly worse held-out loss and a lower frozen CE.
- **SFT costs retention**, and the cost grows with the learning rate. A lower learning rate recovers part of it at a
  higher held-out loss.
- **Limits:** three seeds; human scores on one seed and 60 prompts, by the authors; tuning done once for the control;
  one dataset; 146M parameters, so the model is still weak (only 24–34% of the replies fully meet the
  instruction).

Cost: 89.8 GPU-hours of training on Quadro RTX 6000 GPUs (department SLURM cluster), every run, failed ones included,
in [`docs/SFT_LEDGER.md`](docs/SFT_LEDGER.md); about 16 GPU-hours of evaluation on an RTX 5070. The 50B pretraining
tokens of the base are inherited and not counted. Machine-readable summary: [`result.json`](result.json).

## Figures

All figures are generated from the logged metrics and the evaluation outputs: `python -m sft.plot_curves` (training)
and `python -m sft.plot_blind` (human scores). Data behind the dev curves: [`dev_points.csv`](docs/figures/sft/dev_points.csv).

**Final runs.** Train and dev loss of the 3 arms × 3 seeds and the 0.1× probe. A's train loss includes the user
tokens, so it has its own panel. The learning rate decays to 0 over the last 30% of updates; mid-run dev points do
not rank the runs.

![Training curves of the final runs](docs/figures/sft/finals.png)

**Learning-rate pilots** (150k conversations, 1 epoch, dev only). 0.3× ends lowest; 0.6× and 1× trail until the
decay starts and then drop.

![Learning-rate pilots](docs/figures/sft/pilots_lr.png)

**Epoch pilots** (100k conversations). A second epoch helps, but no more than the same number of fresh conversations
would: the final runs use one epoch on all the data.

![Epoch pilots](docs/figures/sft/pilots_epochs.png)

**Preregistered set and IFEval** (seed 1337). Human scores per criterion, clean endings, and IFEval for the same
checkpoints; the dashed line is the IFEval score of the prompt text itself used as the reply.

![Preregistered set overview](docs/figures/sft/prereg_overview.png)

**Human score per category** (12 prompts each). SFT gains in every category; nonsense requests (false premises)
stay the weakest.

![Human score per category](docs/figures/sft/prereg_by_category.png)

**Every prompt**: base (plain prompt) against the control. The control is better on 50 of 60 prompts and the base
on 7.

![Human score per prompt](docs/figures/sft/prereg_per_prompt.png)

## Reproducing

Setup, data preparation of the handout and checkpoint download: [`docs/SETUP.md`](docs/SETUP.md) and
[`docs/DISTRIBUTION.md`](docs/DISTRIBUTION.md) (`python3 scripts/download_checkpoints.py --checkpoint 50b`). Our
runs used a SLURM cluster; the job scripts are in [`slurm/`](slurm/) and the cluster setup in
[`docs/SFT_TRAINER.md`](docs/SFT_TRAINER.md).

```bash
# data (CPU): chat data, decontamination, treatment B variant
python -m sft.prepare_sft_data
python -m sft.eval_decontam --src data/sft --out data/sft_decontam
python -m sft.make_train_variant --src data/sft_decontam --out data/sft_decontam_no_smol-contraints --exclude-source smol-contraints

# tests (CPU)
python -m unittest discover -s tests -v

# training (GPU, one final run; seeds with SEED_BASE=1337 sbatch --array=1-2)
RUN_NAME=final_control DATA_DIR=data/sft_decontam SFT_ARGS="--lr 1.8e-4 --muon-lr 2.4e-4" sbatch slurm/sft_train.sh

# evaluation of one checkpoint (dev; test only for final checkpoints)
python sft/eval_checkpoint.py --checkpoint runs/final_control/final.pt --expected-sha256 <sha256> \
    --out-dir runs/eval/final_control --split dev

# chat with a checkpoint (same generator as the evaluation)
python sft/chat_generate.py --checkpoint runs/final_control/final.pt --prompt "What is the capital of France?"
```

Exact commands, commits and SHA256 of every data file and checkpoint: [`docs/SFT_LEDGER.md`](docs/SFT_LEDGER.md),
[`docs/REPORT_P1_data.md`](docs/REPORT_P1_data.md) §9, [`docs/REPORT_P3_evaluation.md`](docs/REPORT_P3_evaluation.md)
§2 and §7. Training data, checkpoints and evaluation outputs (`data/`, `runs/`) are not in Git; the commands above
rebuild the data, and the checkpoints are identified by their SHA256.

## Repository map

```text
report/                   Final 2-page report (LaTeX, course template)
result.json               Machine-readable summary of the main run
sft_train.py              SFT trainer (P2)
sft/                      Chat template, data pipeline, evaluators, blind scoring, plots (P1, P2, P3)
sft/eval_sets/            Frozen IFEval subset, preregistered prompt set, rubric, decontamination n-grams
slurm/                    SLURM job scripts (training, CPU steps, GPU checks)
tests/                    CPU tests, including ours (test_sft_train, test_chat_template, test_eval_*, ...)
docs/                     Section drafts, run ledger, decision logs, figures; handout docs (setup, protocol, baseline)
docs/figures/sft/         All figures above
model.py, train.py, ...   Handout model and pretraining code (muon.py: one FP16 option added)
scripts/                  Handout scripts: install, checks, benchmark and loss evaluation, checkpoint download
baselines/                Handout reference results, frozen validation set and tokenizer
```

| Document | Content |
|---|---|
| [`docs/REPORT_P1_data.md`](docs/REPORT_P1_data.md) | Chat template, dataset choice, pipeline, decontamination, statistics, data findings |
| [`docs/REPORT_P2_training.md`](docs/REPORT_P2_training.md) | Training setup, checks, pilots, final runs, cost |
| [`docs/REPORT_P3_evaluation.md`](docs/REPORT_P3_evaluation.md) | Evaluation protocol, all results, failure cases |
| [`docs/SFT_LEDGER.md`](docs/SFT_LEDGER.md) | Every run (failed ones included), GPU calendar, GPU-hours, hashes |
| [`docs/P3_decisions.md`](docs/P3_decisions.md), [`docs/RICK.md`](docs/RICK.md) | Decision logs of P3 and P1 (the latter in Italian) |
| [`docs/P3_blind_scoring.md`](docs/P3_blind_scoring.md) | Instructions for the blind scoring (`sft/blind_scorer.html`) |
| [`docs/PROTOCOL.md`](docs/PROTOCOL.md), [`docs/SETUP.md`](docs/SETUP.md), [`docs/BASELINE.md`](docs/BASELINE.md) | Handout: comparison rules, setup, reference model |

The handout code and documents are by the course staff ([spindro/miniple-challenge](https://github.com/spindro/miniple-challenge));
the SFT pipeline, evaluation, documents under `docs/` named above and the report are ours.
