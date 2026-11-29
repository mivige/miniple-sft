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
| `data/sft_decontam` (**final control, treatment A**): `sft/eval_decontam.py`, match file `bb4132f3…c4dc` | 1072713 | 468,488 (−483: smol-contraints 480, smol-magpie-ultra-short 2, everyday-conversations 1; train only; `train.jsonl` sha256 `ed5e4b27…241e` = P1's) | 365,235,934 | 298,951,846 | identical to `data/sft` (4 matches left, all smol-contraints) | identical to `data/sft` (1 match left) |
| `data/sft_decontam_no_smol-contraints` (**final treatment B**) | 1072714 | 435,849 (−32,639 remaining smol-contraints) | 358,241,197 | 294,562,082 | identical to `data/sft` | identical to `data/sft` |
| `data/sft_mock` (development only) | 1072463 | 160 | 133,475 | 109,523 | 40 / 22,612 | 40 / 9,341 |

## Checks

| Job | What | Result |
|---|---|---|
| 1072473 | CPU unit tests (`STEP=tests`) | 68/68 OK |
| 1072464 | Chat-token embeddings of the 50B checkpoint | 8 unused special tokens untrained (see `docs/SFT_TRAINER.md`); `<\|bos\|>` trained |
| 1072466 | GPU checks on mock (node111, Quadro RTX 6000) | FP16 vs FP32 dev loss 1.96600 vs 1.96575; padding rel. loss diff 2.4e-5; Newton–Schulz FP16 rel. diff ≤ 0.42% (BF16 ≤ 3.3%); fwd+bwd worst case 15.3k positions/s at 16,384 tokens/microbatch (18.1 GiB), OOM at 32,768; overfit-10 train loss 1.87 → 0.0008; smoke 30 updates dev 1.958 → 1.798. GPU time 10 min |
| — (P3) | Cross-check with P3's independent evaluator (`sft/eval_assistant_loss.py`: one conversation per forward, no padding, CE on full logits), RTX 5070, on `pilot150k_lr0.3x/final.pt` (sha256 b6138e9e…7065, verified) and `data/sft/dev.jsonl` (sha256 = manifest) | P3: FP16 1.210638, FP32 (no TF32) 1.210605, 1,254,252 loss tokens; ours (FP16, padded batches, chunked CE) 1.21063 → match, same token count |

## Runs

All runs: `sbatch slurm/sft_train.sh`, defaults of `sft_train.py` unless listed (tokens/update 65,536, microbatch 16,384, warmup 2%, cooldown 30% to 0, Muon wd 0, clip 1.0, FP16, `--chat-token-init mean`, `--loss-on assistant`). LR "k×" = AdamW `--lr` 6e-4·k and Muon `--muon-lr` 8e-4·k (pretraining peaks). Dev = all 2,000 dev conversations (1,254,252 loss tokens). GPU-h from `sacct` Elapsed (1 GPU). Hardware Quadro RTX 6000.

| Date | Run / job id(s) | Purpose | Data | Commit | SFT_ARGS | Seed | Input tokens (non-pad) | Loss tokens | GPU-h | Result (final dev assistant loss) | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-27 | gpu checks / 1072456 | GPU checks | mock | 0be1c69 | — | — | — | — | 0.00 | FAILED: packages missing in env | fixed env |
| 2026-11-27 | gpu checks / 1072466 | GPU checks, overfit-10, smoke | mock | 0be1c69 | see `slurm/sft_gpu_checks.sh` | 1337 | — | — | 0.17 | all checks pass (see Checks) | trainer OK |
| 2026-11-27 | test_resume / 1072482 → 1072483 | save-on-signal + resume on the cluster | data/sft | f8469d5 | `--max-train-conversations 50000 --eval-interval 0`, `--time` 12 / 20 min | 1337 | — | — | 0.37 | signal → saved at update 55 → resumed at 55/590 → signal → saved at 234 | resume OK; run deleted |
| 2026-11-27 | pilot150k_lr0.3x / 1072486, pilot100k_ep1 / 1072487, pilot100k_ep2 / 1072488 | (pilots) | data/sft | f8469d5 | as below | 1337 | 0 | 0 | 0.00 | FAILED at start: node125 has no `/etc/anaconda3` | resubmitted with `--exclude=node125` |
| 2026-11-27 | pilot150k_lr0.03x / 1072484 | LR pilot | data/sft, 150k subset | f8469d5 | `--max-train-conversations 150000 --eval-interval 200 --lr 1.8e-5 --muon-lr 2.4e-5` | 1337 | 116,929,525 | 95,713,309 | 2.31 | 1.34580 (sha256 `54253252d7acdee7ec861ca326d80ec89c9883596ca73173e07d51d8e310e20d`) | — |
| 2026-11-27 | pilot150k_lr0.1x / 1072485 | LR pilot | data/sft, 150k subset | f8469d5 | `... --lr 6e-5 --muon-lr 8e-5` | 1337 | 116,929,525 | 95,713,309 | 2.32 | 1.25384 (sha256 `e82df4fa069929d84058e083ae51a004047326a703ef7e8182e072258a62a31d`) | — |
| 2026-11-27 | pilot150k_lr0.3x / 1072497 | LR pilot | data/sft, 150k subset | f8469d5 | `... --lr 1.8e-4 --muon-lr 2.4e-4` | 1337 | 116,929,525 | 95,713,309 | 2.29 | **1.21063** (sha256 b6138e9e…7065) | best so far, at grid edge → extend grid (0.6×, 1×) |
| 2026-11-27 | pilot100k_ep1 / 1072498 | epochs pilot | data/sft, 100k subset | f8469d5 | `--max-train-conversations 100000 --eval-interval 200 --lr 6e-5 --muon-lr 8e-5 --epochs 1` | 1337 | 77,900,855 | 63,750,780 | 1.57 | 1.29116 | — |
| 2026-11-28 | pilot100k_ep2 / 1072499 | epochs pilot | data/sft, 100k subset | f8469d5 | `... --epochs 2` | 1337 | 155,801,710 | 127,501,560 | 3.02 | 1.24147 | 2 epochs better at 0.1× → repeat at 0.3× |
| 2026-11-28 | pilot150k_lr0.6x / 1072548 | LR pilot (grid extension) | data/sft, 150k subset | f8469d5 | `... --lr 3.6e-4 --muon-lr 4.8e-4` | 1337 | 116,929,525 | 95,713,309 | 2.25 | 1.22402 (sha256 52c994b5…50f3) | worse than 0.3× |
| 2026-11-28 | pilot150k_lr1x / 1072549 | LR pilot (grid extension) | data/sft, 150k subset | f8469d5 | `... --lr 6e-4 --muon-lr 8e-4` | 1337 | 116,929,525 | 95,713,309 | 2.24 | 1.25751 (sha256 de5163f3…1980) | worse than 0.3× → **LR 0.3× chosen** |
| 2026-11-28 | pilot100k_ep1_lr0.3x / 1072550 | epochs pilot | data/sft, 100k subset | f8469d5 | `--max-train-conversations 100000 --eval-interval 200 --lr 1.8e-4 --muon-lr 2.4e-4 --epochs 1` | 1337 | 77,900,855 | 63,750,780 | 1.50 | 1.24692 (sha256 f5e21512…7ecd) | — |
| 2026-11-28 | pilot100k_ep2_lr0.3x / 1072551 | epochs pilot | data/sft, 100k subset | f8469d5 | `... --epochs 2` | 1337 | 155,801,710 | 127,501,560 | 2.98 | 1.21108 (sha256 232f861e…5e35) | 2nd epoch helps on 100k, but 150k × 1 epoch (1.21063, 25% fewer tokens) is as good → **1 epoch on full data chosen** |

| 2026-11-28 | final_control / 1072715 (spare segment 1072716 not needed) | **final control** | data/sft_decontam | 4d67ab1 | `--lr 1.8e-4 --muon-lr 2.4e-4` | 1337 | 365,235,934 | 298,951,846 | 6.93 | 1.11764 (sha256 `8932dd99df9252587887d8bb32774c2053dc08c8f297f70ad029f12e38202cc0`) | → P3 |
| 2026-11-28 | final_trtA_allloss / 1072717 (spare 1072718 not needed) | **final treatment A**: loss on all tokens | data/sft_decontam | 4d67ab1 | `... --loss-on all` | 1337 | 365,235,934 | 365,235,934 | 7.02 | 1.11985 (sha256 `721379621e78e986c2e8e8529b9e1c4b27ede9e255168d2f8664f7fd9a321b94`) | → P3 |
| 2026-11-28 | final_trtB_nosmolc / 1072719 (spare 1072720 not needed) | **final treatment B**: train without smol-contraints | data/sft_decontam_no_smol-contraints | 4d67ab1 | `--lr 1.8e-4 --muon-lr 2.4e-4` | 1337 | 358,241,197 | 294,562,082 | 6.72 | 1.12619 (sha256 `8267e6fe4a44a6c567e0ce78bb4f9eb1185efa45219e2321a4617e0a7a96cc7a`) | → P3 |

Final runs, seed 1337: dev assistant loss is a common yardstick only for control vs treatment A. For treatment B it is not neutral, since dev still contains smol-contraints conversations that B never trained on. One seed per arm, so differences of 0.002–0.009 are not yet evidence; the decision between arms comes from P3's evaluation.

**Pilot decision (dev only, seed 1337).** LR grid on 150k × 1 epoch: 0.03× 1.34580, 0.1× 1.25384, **0.3× 1.21063**, 0.6× 1.22402, 1× 1.25751, so the minimum is inside the grid at 0.3× (`--lr 1.8e-4 --muon-lr 2.4e-4`). Epochs: a second pass over 100k conversations lowers dev loss (0.3×: 1.24692 → 1.21108; 0.1×: 1.29116 → 1.24147), but at a similar token count fresh data is at least as good as repetition (150k × 1 = 116.9M input tokens → 1.21063 vs 100k × 2 = 155.8M → 1.21108). The full train set is 3.1× the 150k pilot, so the final runs use **1 epoch** over all of `data/sft` (≈ 365M input tokens, ≈ 7 h). Caveat: the full run has ≈ 5,575 updates vs 1,771 in the pilot; the LR optimum was not re-measured at that length. Single seed per pilot; differences below ~0.005 are not treated as meaningful.

Measured throughput (pilots): ~15.2k non-padding input tokens/s, padding 18.8%, peak 18.2 GiB allocated / 19.1 GiB reserved, 0 skipped updates; dev evaluation 24.5 s.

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
