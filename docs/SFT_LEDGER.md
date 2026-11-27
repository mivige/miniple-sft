# SFT experiment ledger and GPU calendar (Track E, P2)

Every job goes here, failed ones included. Numbers only from logs/`metrics.jsonl`/`sacct`;
nothing is filled in before the job has run. GPU-hours = `sacct -j <id> --format=Elapsed`
× GPUs, summed over all segments of a run (replayed work included).

The inherited pretraining budget of the base model (50B tokens, `baselines/50b/`) is
**not** part of these totals.

## Base model

| Item | Value |
|---|---|
| Checkpoint | `baselines/50b/final_l3_mix.pt` |
| SHA256 | `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898` |
| Inherited pretraining | 49,999,872,000 tokens (reported separately) |

## Data (counts from `sft_train.py --prepare-cache-only`)

Input tokens = `len(ids) - 1` per conversation (P1's manifest counts `len(ids)`); loss tokens = assistant content + `<|assistant_end|>`.

| Data dir | Job | Train conversations | Train input tokens | Train loss tokens | Dev (conv / loss tokens) | Test (conv / loss tokens) |
|---|---|---|---|---|---|---|
| `data/sft` (control, treatment A) | 1072474 | 468,971 | 365,370,589 | 299,032,421 | 2,000 / 1,254,252 | 2,000 / 1,269,667 |
| `data/sft_no_smol-contraints` (treatment B) | 1072476 | 435,852 (−33,119 smol-contraints, train only) | 358,243,366 | 294,564,035 | identical to `data/sft` | identical to `data/sft` |
| `data/sft_mock` (development only) | 1072463 | 160 | 133,475 | 109,523 | 40 / 22,612 | 40 / 9,341 |

## Checks

| Job | What | Result |
|---|---|---|
| 1072473 | CPU unit tests (`STEP=tests`) | 68/68 OK |
| 1072464 | Chat-token embeddings of the 50B checkpoint | 8 unused special tokens untrained (see `docs/SFT_TRAINER.md`); `<\|bos\|>` trained |
| 1072466 | GPU checks on mock (node111, Quadro RTX 6000) | FP16 vs FP32 dev loss 1.96600 vs 1.96575; padding rel. loss diff 2.4e-5; Newton–Schulz FP16 rel. diff ≤ 0.42% (BF16 ≤ 3.3%); fwd+bwd worst case 15.3k positions/s at 16,384 tokens/microbatch (18.1 GiB), OOM at 32,768; overfit-10 train loss 1.87 → 0.0008; smoke 30 updates dev 1.958 → 1.798. GPU time 10 min |

## Runs

| Date | Run / job id(s) | Purpose | Data (manifest SHA256) | Commit | Command / SFT_ARGS | Seed | Input tokens (non-pad) | Loss tokens | GPU-h | Result (dev assistant loss) | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | | | |

## GPU calendar

| Slot (date, time) | Who | Job | GPUs | Notes |
|---|---|---|---|---|
| | | | | |

## Totals

| | Value |
|---|---|
| SFT GPU-hours (all jobs) | |
| of which pilots / failed | |
| SFT input tokens (non-padding), all runs | |
| SFT loss tokens, all runs | |
