# Training and cost (Track E) – draft, P2

Draft of the training part of the team report (`templates/REPORT.md`). The method and the commands go into
*Method* and *Reproduction*, the tables into *Results*, the cost and the caveats into *Cost and limitations*.
Status on 2026-12-02: all training is complete (pilots, the three arms × seeds 1337/1338/1339, the full-data
LR 0.1× probe), and P3 has evaluated every final checkpoint and the probe. Only P3's blind scoring of the
preregistered set is still open.

Every training number comes from `docs/SFT_LEDGER.md`, which is taken from the cluster logs, `metrics.jsonl` and
`sacct`. Evaluation numbers come from P3 (`docs/P3_decisions.md`, `docs/REPORT_P3_evaluation.md`) and are
marked as P3's.

## 1. Training setup

**Starting point.** The supplied 50B base model `baselines/50b/final_l3_mix.pt`, SHA256
`957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`. It was pretrained on 49,999,872,000
tokens. That budget is inherited and reported separately: it is not part of the SFT totals below.
- Only `model` and `model_config` are loaded.
- The pretraining optimizer, schedule, RNG and loader state are discarded.
- A fresh optimizer and schedule start at update 0.

**Parameters.** Full fine-tuning with no adapters and no extra parameters:
- total = trainable = deployed = 146,496,016;
- this lies inside the band 131,846,415–161,145,617;
- the tied embedding is counted once, the PLE table and the attention sinks are included;
- the count is checked by `tests/test_sft_train.py` and logged in every `metadata.json`.

The output checkpoint has the base format plus SFT metadata (`{"model", "model_config", "sft"}`). It loads like
the base model.

**Chat tokens.** The four chat tokens 32760–32763 were never trained in the base model:
- their token rows are nearly identical (norm ≈ 5.44, cosine 0.92 to their mean);
- their PLE rows are still at initialization norm (≈ 0.68, against 14.08 ± 1.71 for ordinary rows);
- source: job 1072464, `sft/inspect_chat_embeddings.py`.

Before the first update, their rows in the token embedding and in the PLE table are set to
mean(ordinary rows) + N(0, (0.1·std)²), with the noise seeded by `--seed`. The rows before and after are logged
in `metadata.json`.

**Objective and batching** (`sft_train.py`, `sft/sft_data.py`):
- **Template and shift.** P1's template `sft/chat_template.render`, with `x = ids[:-1]` and `y = ids[1:]`; the
  loss is computed where `mask[1:] == 1`.
- **Rows.** One conversation per row, right padding and no packing, so attention never crosses conversations.
- **Updates.**
  - Each update holds ≥ 65,536 non-padding input tokens, from a seeded shuffle per epoch.
  - Inside each update, conversations are sorted by length and cut into microbatches of ≤ 16,384 padded
    positions, with lengths rounded up to 64.
- **Loss.** Σ CE over the loss positions of the whole update / number of loss positions in the update, so
  every supervised token has the same weight and accumulation equals one large batch.
- **Modes.** `--loss-on assistant` (control, treatment B) supervises assistant content + `<|assistant_end|>`;
  `--loss-on all` (treatment A) supervises every non-padding target.
- **Dev metric.** Dev loss is always the assistant-token loss, whatever the training mode.

**Optimizer and schedule.**
- `MuonAdamW` from `muon.py`, with the same parameter groups as pretraining:
  - Muon for hidden matrices;
  - AdamW for embeddings, norms and sinks.
- β = (0.9, 0.95), weight decay 0, gradient clip 1.0.
- `train.wsd_lr`: 2% linear warmup, constant, then linear decay to 0 over the last 30%.
- LR "k×" means AdamW 6e-4·k and Muon 8e-4·k, i.e. k times the pretraining peaks.

**Precision and hardware.** Quadro RTX 6000 (Turing, sm_75, 24 GB) on the department SLURM cluster.
- FP16 autocast with `GradScaler` (Turing has no BF16) and FP32 master weights.
- Newton–Schulz in FP16 and SDPA attention (no FlashAttention-2 on Turing).
- Updates skipped by the scaler (non-finite gradients): 1 in `final_control_seed1338` (one of 5,531),
  0 in every other pilot and final run.

**Token accounting** (`docs/PROTOCOL.md`, *What counts as a token*):
- logged separately: non-padding input tokens (`len(ids) − 1` per conversation), loss tokens, padded
  positions, and replayed updates after an interruption;
- every final run is exactly one epoch, so exposures = input tokens;
- padding is about 19% of the processed positions and is not counted as data.

## 2. Correctness checks (before any pilot)

| Check | Job | Result |
|---|---|---|
| Unit tests on CPU, tiny model (`tests/test_sft_train.py`, `tests/test_make_train_variant.py`): shift and mask, padding and batchmate invariance, accumulation vs one batch (incl. explicit logits), empty mask, overfit, chat-token init, parameter inventory, resume = uninterrupted, changed configuration / wrong base hash rejected | 1072473 | 68/68 OK |
| FP16 vs FP32 dev loss, real model (mock dev) | 1072466 | 1.96600 vs 1.96575 |
| Padding invariance under FP16, real model | 1072466 | relative loss difference 2.4e-5 |
| Newton–Schulz FP16 vs FP32 on the real shapes | 1072466 | ≤ 0.42% |
| Overfit 10 conversations | 1072466 | train loss 1.87 → 0.0008 |
| Save on SIGUSR1 + resume on the cluster | 1072482 → 1072483 | saved at update 55, resumed at 55, saved again at 234 |
| Cross-check with P3's independent evaluator (one conversation per forward, no padding, full logits) | P3 | pilot 0.3×: P3 1.210638 (FP16) / 1.210605 (FP32) vs ours 1.21063; final control: P3 1.117627 (FP32) vs ours 1.11764; same 1,254,252 loss tokens |

## 3. Pilots (dev only, seed 1337, `data/sft` before decontamination, commit `f8469d5`)

Learning rate: 150,000 train conversations × 1 epoch (116,929,525 input / 95,713,309 loss tokens each).

| LR | AdamW / Muon | Dev assistant loss | GPU-h | Frozen CE (P3) |
|---|---|---|---|---|
| 0.03× | 1.8e-5 / 2.4e-5 | 1.34580 | 2.31 | 2.954 |
| 0.1× | 6e-5 / 8e-5 | 1.25384 | 2.32 | 3.068 |
| **0.3×** | 1.8e-4 / 2.4e-4 | **1.21063** | 2.29 | 3.290 |
| 0.6× | 3.6e-4 / 4.8e-4 | 1.22402 | 2.25 | 3.523 |
| 1× | 6e-4 / 8e-4 | 1.25751 | 2.24 | 3.723 |

Base model frozen CE: 2.800 (P3).

Epochs: 100,000 train conversations.

| LR | 1 epoch | 2 epochs |
|---|---|---|
| 0.1× | 1.29116 (77.9M input tokens, 1.57 GPU-h) | 1.24147 (155.8M, 3.02 GPU-h) |
| 0.3× | 1.24692 (77.9M, 1.50 GPU-h) | 1.21108 (155.8M, 2.98 GPU-h) |

**Decision, taken on dev loss only before any final run: LR 0.3×, 1 epoch on the full train set.**
- **LR.** The dev minimum lies inside the grid, at 0.3×.
- **Epochs.** A second epoch helps on 100k conversations. But 150k × 1 epoch (116.9M tokens, 1.21063) matches
  100k × 2 epochs (155.8M tokens, 1.21108), so fresh data is worth at least as much as repetition. The full
  train set is 3.1× the 150k pilot.

The frozen-CE column was measured by P3 *after* the choice. It shows that forgetting grows steadily with LR,
which dev loss alone does not see (§6).

## 4. Final runs (seeds 1337/1338/1339, code of commit `4d67ab1`, LR 0.3×, 1 epoch)

**Data.** P1's `data/sft` after decontamination against P3's evaluation sets (`sft/eval_decontam.py`, match
file `bb4132f3…c4dc`).
- `data/sft_decontam` removes 483 train conversations, mostly constraint boilerplate: `train.jsonl` sha256
  `ed5e4b27…241e`, identical to P1's.
- Treatment B additionally drops the remaining 32,639 `smol-contraints` train conversations.
- dev and test are byte-identical in all data directories.

Per run (train conversations: 468,488 for control and A, 435,849 for B; input and loss tokens are the same
for every seed of an arm):

| Arm | Input tokens (non-pad) | Loss tokens |
|---|---|---|
| Control | 365,235,934 | 298,951,846 |
| Treatment A: loss on all tokens | 365,235,934 | 365,235,934 (of which 298,951,846 assistant) |
| Treatment B: no smol-contraints | 358,241,197 | 294,562,082 |

| Run | Seed | GPU-h | Dev loss (ours, FP16) | Test loss (P3, FP32) | SHA256 |
|---|---|---|---|---|---|
| Control | 1337 | 6.93 | 1.11764 | 1.11423 | `8932dd99df9252587887d8bb32774c2053dc08c8f297f70ad029f12e38202cc0` |
| Control | 1338 | 6.82 | 1.11732 | 1.11337 | `da4c28365c9ad16482bd686c678cc4f35981011e63e6bba523411d02e5c4bfa2` |
| Control | 1339 | 6.85 | 1.11674 | 1.11397 | `f277c11e7dc14d250b161761deb71e04a584f6c62eea7842dc8c128adf5d3835` |
| Treatment A | 1337 | 7.02 | 1.11985 | 1.11682 | `721379621e78e986c2e8e8529b9e1c4b27ede9e255168d2f8664f7fd9a321b94` |
| Treatment A | 1338 | 6.97 | 1.11963 | 1.11596 | `ed4a611fcf4c3f6bbdb326f5b9b8e4950bc0a9c988c6ed30bfccf863a5bf5c08` |
| Treatment A | 1339 | 7.02 | 1.11930 | 1.11652 | `d0c72d2116ea5fc1bb7a170f45ca47bd168129a164f11ae12e465a2926226577` |
| Treatment B | 1337 | 6.72 | 1.12619 | 1.12037 | `8267e6fe4a44a6c567e0ce78bb4f9eb1185efa45219e2321a4617e0a7a96cc7a` |
| Treatment B | 1338 | 6.77 | 1.12657 | 1.12112 | `b8e47a9f9cc847d31457376e367935d3ff9ee48316840e74c421d82dbbd9cb26` |
| Treatment B | 1339 | 6.73 | 1.12610 | 1.12019 | `b0cea740a4f99b1fb018d614debb882b94bc43095c3d85206bfecc9aaebc3e88` |
| Forgetting probe: control at LR 0.1× (not part of the arm comparison) | 1337 | 6.87 | 1.15357 | 1.15066 | `48c16fa52614a35f1ecc9e1721691d2f5751cdc22fef2d2e266429f3349f1fb0` |

P3 re-measured the dev loss of every checkpoint in FP32 with an independent evaluator, and it matches ours to
within 4e-5.

Held-out assistant-token loss over the 3 seeds, mean ± SD (n−1):

| Arm | Dev (ours) | Test (P3) |
|---|---|---|
| Control | 1.11723 ± 0.00046 | 1.11386 ± 0.00044 |
| Treatment A | 1.11959 ± 0.00028 | 1.11643 ± 0.00044 |
| Treatment B | 1.12629 ± 0.00025 | 1.12056 ± 0.00049 |
| Probe, LR 0.1× (1 seed) | 1.15357 | 1.15066 |

Paired with the control of the same seed (P3, paired t-test over 3 seeds):
- A − control on test: +0.00259 / +0.00259 / +0.00255, mean +0.0026, t(2) = 224, p = 2e-5;
- B − control on test: +0.00614 / +0.00775 / +0.00622, mean +0.0067, t(2) = 12.8, p = 0.006.

A ends above the control by 0.0024 on dev and 0.0026 on test, five to six times the seed SD, on every seed. The
effect is consistent but small. The seed changes the data order and the chat-token init noise.

**Common features of all final runs and the probe:**
- Each finished in one job: no interruption and no replayed updates.
- Throughput end to end, including evaluations and checkpointing: about 14.6k non-padding input tokens/s.
- Peak memory: 19.07–19.09 GiB reserved out of 24 GiB (pilots: 18.2–18.5 GiB allocated).
- Dev evaluation of all 2,000 conversations took 24.5 s.

**Dev loss for treatment B.** It is not a neutral comparison: dev still contains `smol-contraints`
conversations, which B never trained on. B is compared on P3's metrics.

**Curves.** Made with `python -m sft.plot_curves` (`STEP=plots`, from `metrics.jsonl`). Figures are in
`docs/figures/sft/`, and every dev point is in `dev_points.csv`.
- `finals.png`: train and dev loss of the 3 arms × 3 seeds and the probe, against non-padding input tokens.
- `pilots_lr.png`: dev loss of the LR pilots.
- `pilots_epochs.png`: dev loss of the epoch pilots.

Mid-run dev points do not rank LRs, because of the schedule (constant LR, then linear decay to 0 over the last
30% of updates):
- the LR 0.1× probe is *below* the 0.3× control at the dev points from 99M to 264M tokens (updates 1,500–4,000)
  and ends above it (1.154 vs 1.118);
- treatment A is slightly *below* the control (by 0.001–0.002) while the LR is constant and crosses above it only
  during the decay, on all 3 seeds, so its final gap is an end-of-run difference, not a constant offset;
- in the LR pilots, 0.6× and 1× trail until the decay starts (about 80M tokens) and then drop steeply.

Only end-of-run values are compared. Treatment B's dev loss is slightly above the other arms along the whole
run, and the seeds of each arm overlap closely.

P3's evaluation summary, mean ± SD over the 3 seeds; base and probe are single models (details in
`docs/REPORT_P3_evaluation.md`):

| Run | IFEval prompt strict | McNemar vs control, per seed | Frozen CE | Mean of 4 benchmarks |
|---|---|---|---|---|
| Base model (chat) | 22.00% | p = 0.48 / 0.32 / 0.17 | 2.800 | 48.36 |
| Control | 19.45 ± 0.79% | — | 3.4526 ± 0.0007 | 44.03 ± 0.09 |
| Treatment A | 19.19 ± 2.02% | p = 0.53 / 0.69 / 0.53 (pooled p = 0.84) | 3.3331 ± 0.0040 | 43.82 ± 0.10 |
| Treatment B | 9.69 ± 0.23% | p = 1.1e-9 / 8.4e-9 / 9.4e-8 | 3.4500 ± 0.0035 | 43.91 ± 0.20 |
| Probe, LR 0.1× (seed 1337) | 16.50% | p = 0.034 / 0.11 / 0.21 vs control seeds 1337 / 1338 / 1339 | 3.1810 | 46.08 |

- **Treatment B** halves IFEval on every seed, and its loss is higher on every seed.
- **Treatment A** shows no detectable IFEval difference from the control. Seed 1337's +1.2 pp was seed noise: A's seed SD is
  2.0 pp. A's frozen CE is lower than the control's on all 3 seeds.
- **Retention.** The four benchmarks lose about 2–9 points against the base model in every arm, and the arms are
  within 0.2 points of each other on the mean of 4.
- **Probe.** LR 0.1× recovers about half of the benchmark loss (46.1 against 44.0, base 48.4) and about 40% of the
  frozen-CE increase. The price is a test loss 0.036 higher than the same-seed control (1.1507 vs 1.1142).
  IFEval is probably lower too, but one probe seed does not establish it: 16.5% against a control mean of 19.4%.
  The difference is significant only against control seed 1337 (20.2%, p = 0.034), the control's best IFEval
  seed, and not against 1338 and 1339 (p = 0.11 and 0.21).

## 5. Cost

Units: GPU-hours = `sacct` Elapsed × 1 GPU (Quadro RTX 6000), summed over all segments, including failed
jobs.

| Item | GPU-h | Non-padding input tokens | Loss tokens |
|---|---|---|---|
| Checks and environment (interactive checks, GPU checks, resume test) | 0.57 | not kept; resume-test run deleted, about 234 updates | — |
| Failed GPU jobs (1072451, 1072456 env; 1072486–88 node without conda) | < 0.01 (failed at start) | 0 | 0 |
| Pilots, 9 runs | 20.50 | 1,052,052,755 | 861,071,225 |
| Final runs, seed 1337, 3 runs | 20.66 | 1,088,713,065 | 958,749,862 |
| Final runs, seeds 1338/1339, 6 runs | 41.16 | 2,177,426,130 | 1,917,499,724 |
| Forgetting probe, LR 0.1× | 6.87 | 365,235,934 | 298,951,846 |
| Spare chained segments (exited at once) | 0.05 | 0 | 0 |
| **Total** | **89.81** | **4,683,427,884** (+ checks) | **4,036,272,657** |

Loss tokens include treatment A's all-token targets. GPU-hours are summed from exact `sacct` seconds
(323,309 s), so the rounded rows can differ by 0.01. There was no interruption or replay in any pilot or final
run. Of the 89.81 GPU-h, 61.82 are the nine final runs, 20.50 the pilots and 6.87 the probe.

**CPU jobs.** Data preparation, caches, tests, decontamination and the variant ran as CPU-only jobs (8 CPUs,
no GPU): 1.32 h of wall clock in total (4,744 s), failed jobs included. The largest are P1's data with its cache
(0:23:20) and the decontamination with its cache (0:20:59). Full list in `docs/SFT_LEDGER.md`.

**Calendar.** The GPU calendar is in `docs/SFT_LEDGER.md`: up to 4 jobs at a time on the `thesis` partition,
from 2026-11-27 18:27 to 2026-11-30 17:39 UTC.

**Inherited cost.** The base model's 49,999,872,000 pretraining tokens, which are not part of these totals.

**P3's evaluation** runs on P3's own RTX 5070 and is not part of these GPU-hours.

## 6. Limitations (training side)

- **Three seeds per arm.** The seed SD of the loss is 0.0003–0.0005. That is enough to show that the gap
  between A and the control (0.0026 on test) is consistent, not that it matters. IFEval is much noisier: of
  509 prompts, 97 (control), 91 (A) and 58 (B) pass on only one or two of the three seeds, and A's seed SD is
  2.0 pp (P3).
- **Tuning budget not matched.** The LR and the number of epochs were tuned once, with the control recipe, on
  data before decontamination, and reused unchanged for treatments A and B. Neither treatment was tuned
  separately.
- **LR choice and forgetting.**
  - The LR was chosen on dev assistant loss only.
  - Frozen CE, measured afterwards, rises steadily with LR (2.954 at 0.03× → 3.723 at 1×).
  - At the chosen 0.3× the final control rises from 2.800 to 3.452.
  - Because test results have now been seen, the final LR is **not** changed. The full-data 0.1× run is
    reported as a separate forgetting probe.
- **Schedule length.** The LR optimum was measured on 1,771-update pilots and not re-measured at the
  full-data run length.
- **FP16 instead of BF16** (hardware). The loss difference against FP32 was checked (1.96600 vs 1.96575;
  P3: 1.117627 FP32 vs our 1.11764 FP16).
- **Pilot data.** The pilots used `data/sft` before decontamination, which differs by 483 train conversations
  (0.1%).
- **Probe is one seed.** The LR 0.1× run is a single seed (1337), so its IFEval drop is likely, not established
  (§4).

**Next experiment** to resolve the largest uncertainty, the loss/forgetting trade-off. Lowering the LR alone
does not resolve it: at 0.1× the full-data control recovers about half of the benchmark loss but its
test loss is 0.036 higher, and its IFEval is probably lower (one seed). The next step is to keep LR 0.3× and mix pretraining data into SFT.
That is a new, separately labelled data-mixture change and is not part of the current comparison.

## 7. Reproduction (training)

All jobs are submitted from the repo root on the cluster submitter. The environment setup is in
`docs/SFT_TRAINER.md`.

```bash
STEP=decontam sbatch slurm/sft_cpu.sh                         # data/sft -> data/sft_decontam + cache
STEP=variant SRC=data/sft_decontam sbatch slurm/sft_cpu.sh    # -> data/sft_decontam_no_smol-contraints
LR="--lr 1.8e-4 --muon-lr 2.4e-4"
RUN_NAME=final_control      DATA_DIR=data/sft_decontam SFT_ARGS="$LR"                 sbatch slurm/sft_train.sh
RUN_NAME=final_trtA_allloss DATA_DIR=data/sft_decontam SFT_ARGS="$LR --loss-on all"   sbatch slurm/sft_train.sh
RUN_NAME=final_trtB_nosmolc DATA_DIR=data/sft_decontam_no_smol-contraints SFT_ARGS="$LR" sbatch slurm/sft_train.sh
# seeds 1338/1339: same commands with SEED_BASE=1337 sbatch --array=1-2 ...
# dev/test loss of any checkpoint:
python -u sft_train.py --data-dir data/sft_decontam --eval-only --eval-checkpoint runs/<run>/final.pt --eval-split dev
```

**Artifacts.** For each run, `runs/<run>/` holds:
- `config.json`, `metrics.jsonl`, `train.log`;
- `final.pt`, `final.pt.sha256`, `metadata.json`;
- SLURM logs in `logs/sft_train_<jobid>.{out,err}`.

Data manifests are in `data/<dir>/manifest.json`.
