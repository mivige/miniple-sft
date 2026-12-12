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
| `data/sft_decontam_no_smol-contraints` (**final treatment B**) | 1072714 | 435,849 (−32,639 remaining smol-contraints; `train.jsonl` sha256 `0d73237bff8700d7e52e5582cba3ceeaddf8c0054b23e5d0d6147c57521b6e0f`, `manifest.json` sha256 `5518fba637773f496c6ce1004e01f1ccfd4d73879067c1a49e06018045afb21f`, checked 2026-12-12) | 358,241,197 | 294,562,082 | identical to `data/sft` | identical to `data/sft` |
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
| 2026-11-27 | pilot150k_lr0.03x / 1072484 | LR pilot | data/sft, 150k subset | f8469d5 | `--max-train-conversations 150000 --eval-interval 200 --lr 1.8e-5 --muon-lr 2.4e-5` | 1337 | 116,929,525 | 95,713,309 | 2.31 | 1.34580 (sha256 `54253252d7acdee7ec861ca326d80ec89c9883596ca73173e07d51d8e310e20d`, sent to P3) | — |
| 2026-11-27 | pilot150k_lr0.1x / 1072485 | LR pilot | data/sft, 150k subset | f8469d5 | `... --lr 6e-5 --muon-lr 8e-5` | 1337 | 116,929,525 | 95,713,309 | 2.32 | 1.25384 (sha256 `e82df4fa069929d84058e083ae51a004047326a703ef7e8182e072258a62a31d`, sent to P3) | — |
| 2026-11-27 | pilot150k_lr0.3x / 1072497 | LR pilot | data/sft, 150k subset | f8469d5 | `... --lr 1.8e-4 --muon-lr 2.4e-4` | 1337 | 116,929,525 | 95,713,309 | 2.29 | **1.21063** (sha256 `b6138e9e74ba1abe17d996f40a379753f51ab57215c3106cca1d4cc6718c7065`, sent to P3) | best so far, at grid edge → extend grid (0.6×, 1×) |
| 2026-11-27 | pilot100k_ep1 / 1072498 | epochs pilot | data/sft, 100k subset | f8469d5 | `--max-train-conversations 100000 --eval-interval 200 --lr 6e-5 --muon-lr 8e-5 --epochs 1` | 1337 | 77,900,855 | 63,750,780 | 1.57 | 1.29116 (sha256 `590f291c5fece58505c69ef9ab2cf2962eae1cd62f9c65a9260561b3d831088a`) | not sent to P3 (epochs decision only) |
| 2026-11-28 | pilot100k_ep2 / 1072499 | epochs pilot | data/sft, 100k subset | f8469d5 | `... --epochs 2` | 1337 | 155,801,710 | 127,501,560 | 3.02 | 1.24147 (sha256 `9d5999954c738c77e3817444e898c2686979051b5e3308c706ef9d45ad334f5b`) | not sent to P3; 2 epochs better at 0.1× → repeat at 0.3× |
| 2026-11-28 | pilot150k_lr0.6x / 1072548 | LR pilot (grid extension) | data/sft, 150k subset | f8469d5 | `... --lr 3.6e-4 --muon-lr 4.8e-4` | 1337 | 116,929,525 | 95,713,309 | 2.25 | 1.22402 (sha256 `52c994b51de791fbbc1f7302590e3029baead9274e524c4fe6f7c1e8754850f3`, sent to P3) | worse than 0.3× |
| 2026-11-28 | pilot150k_lr1x / 1072549 | LR pilot (grid extension) | data/sft, 150k subset | f8469d5 | `... --lr 6e-4 --muon-lr 8e-4` | 1337 | 116,929,525 | 95,713,309 | 2.24 | 1.25751 (sha256 `de5163f30f6a9c432a5794e17a959ac135b26f597a5fa8b8ae079df001bb1980`, sent to P3) | worse than 0.3× → **LR 0.3× chosen** |
| 2026-11-28 | pilot100k_ep1_lr0.3x / 1072550 | epochs pilot | data/sft, 100k subset | f8469d5 | `--max-train-conversations 100000 --eval-interval 200 --lr 1.8e-4 --muon-lr 2.4e-4 --epochs 1` | 1337 | 77,900,855 | 63,750,780 | 1.50 | 1.24692 (sha256 `f5e215128087ce629d71a4f27c54ee30fd24faff6e99f9394aa9a53a5afa7ecd`) | not sent to P3 (epochs decision only) |
| 2026-11-28 | pilot100k_ep2_lr0.3x / 1072551 | epochs pilot | data/sft, 100k subset | f8469d5 | `... --epochs 2` | 1337 | 155,801,710 | 127,501,560 | 2.98 | 1.21108 (sha256 `232f861e5f8fa8459ad9fbd07a2237c41f494cb135be38239a54cf7eadd85e35`) | not sent to P3; 2nd epoch helps on 100k, but 150k × 1 epoch (1.21063, 25% fewer tokens) is as good → **1 epoch on full data chosen** |
| 2026-11-28 | final_control / 1072715 (spare segment 1072716 not needed) | **final control** | data/sft_decontam | 4d67ab1 | `--lr 1.8e-4 --muon-lr 2.4e-4` | 1337 | 365,235,934 | 298,951,846 | 6.93 | 1.11764 (sha256 `8932dd99df9252587887d8bb32774c2053dc08c8f297f70ad029f12e38202cc0`) | → P3 |
| 2026-11-28 | final_trtA_allloss / 1072717 (spare 1072718 not needed) | **final treatment A**: loss on all tokens | data/sft_decontam | 4d67ab1 | `... --loss-on all` | 1337 | 365,235,934 | 365,235,934 | 7.02 | 1.11985 (sha256 `721379621e78e986c2e8e8529b9e1c4b27ede9e255168d2f8664f7fd9a321b94`) | → P3 |
| 2026-11-28 | final_trtB_nosmolc / 1072719 (spare 1072720 not needed) | **final treatment B**: train without smol-contraints | data/sft_decontam_no_smol-contraints | 4d67ab1 | `--lr 1.8e-4 --muon-lr 2.4e-4` | 1337 | 358,241,197 | 294,562,082 | 6.72 | 1.12619 (sha256 `8267e6fe4a44a6c567e0ce78bb4f9eb1185efa45219e2321a4617e0a7a96cc7a`) | → P3 |
| 2026-11-29 | final_control_seed1338 / 1072851_1 | final control, seed 2 | data/sft_decontam | b5752a2 (code = 4d67ab1) | `--lr 1.8e-4 --muon-lr 2.4e-4`, `SEED_BASE=1337 --array=1-2` | 1338 | 365,235,934 | 298,951,846 | 6.82 | 1.11732 (sha256 `da4c28365c9ad16482bd686c678cc4f35981011e63e6bba523411d02e5c4bfa2`); **1 update skipped** by the FP16 GradScaler (overflow) | → P3 |
| 2026-11-29 | final_control_seed1339 / 1072851_2 | final control, seed 3 | data/sft_decontam | b5752a2 | same | 1339 | 365,235,934 | 298,951,846 | 6.85 | 1.11674 (sha256 `f277c11e7dc14d250b161761deb71e04a584f6c62eea7842dc8c128adf5d3835`) | → P3 |
| 2026-11-29 | final_trtA_allloss_seed1338 / 1072852_1 | final treatment A, seed 2 | data/sft_decontam | b5752a2 | `... --loss-on all` | 1338 | 365,235,934 | 365,235,934 | 6.97 | 1.11963 (sha256 `ed4a611fcf4c3f6bbdb326f5b9b8e4950bc0a9c988c6ed30bfccf863a5bf5c08`) | → P3 |
| 2026-11-29 | final_trtA_allloss_seed1339 / 1072852_2 | final treatment A, seed 3 | data/sft_decontam | b5752a2 | `... --loss-on all` | 1339 | 365,235,934 | 365,235,934 | 7.02 | 1.11930 (sha256 `d0c72d2116ea5fc1bb7a170f45ca47bd168129a164f11ae12e465a2926226577`) | → P3 |
| 2026-11-29 | final_trtB_nosmolc_seed1338 / 1072853_1 | final treatment B, seed 2 | data/sft_decontam_no_smol-contraints | b5752a2 | `--lr 1.8e-4 --muon-lr 2.4e-4` | 1338 | 358,241,197 | 294,562,082 | 6.77 | 1.12657 (sha256 `b8e47a9f9cc847d31457376e367935d3ff9ee48316840e74c421d82dbbd9cb26`) | → P3 |
| 2026-11-29 | final_trtB_nosmolc_seed1339 / 1072853_2 | final treatment B, seed 3 | data/sft_decontam_no_smol-contraints | b5752a2 | same | 1339 | 358,241,197 | 294,562,082 | 6.73 | 1.12610 (sha256 `b0cea740a4f99b1fb018d614debb882b94bc43095c3d85206bfecc9aaebc3e88`) | → P3 |
| 2026-11-30 | final_control_lr0.1x / 1072854 | **forgetting probe** (not part of the arm comparison; added after P3's pilot forgetting results) | data/sft_decontam | b5752a2 | `--lr 6e-5 --muon-lr 8e-5` | 1337 | 365,235,934 | 298,951,846 | 6.87 | 1.15357 (sha256 `48c16fa52614a35f1ecc9e1721691d2f5751cdc22fef2d2e266429f3349f1fb0`) | → P3 (frozen CE, retention) |
| 2026-11-30 | spare segments 1072855_1/2, 1072856_1/2, 1072857_1/2, 1072858 | chained `afterany` segments in case a run hit 8 h | — | — | same as their runs | — | 0 | 0 | 0.05 | each found its run complete and exited (15–56 s) | — |

All final runs and the probe ran in a single segment (one job each, spares started only after completion): no interruption, no replayed updates (`replayed_updates` 0 in `metrics.jsonl`). Peak reserved memory 19.07–19.09 GiB in every final run. Skipped (non-finite) updates: 1 in `final_control_seed1338`, 0 in all other runs.

**Final runs, 3 seeds (1337 / 1338 / 1339), dev assistant loss (FP16):**

| Arm | 1337 | 1338 | 1339 | Mean | SD (n−1) |
|---|---|---|---|---|---|
| Control | 1.11764 | 1.11732 | 1.11674 | 1.11723 | 0.00046 |
| Treatment A (all-token loss) | 1.11985 | 1.11963 | 1.11930 | 1.11959 | 0.00028 |
| Treatment B (no smol-contraints) | 1.12619 | 1.12657 | 1.12610 | 1.12629 | 0.00025 |

A − control = +0.0024 on the mean; every A seed is above every control seed. Dev assistant loss is a common yardstick only for control vs treatment A; for treatment B it is not neutral (dev still contains smol-contraints conversations B never trained on). The seed changes the data order and the chat-token init noise. The decision between arms comes from P3's evaluation. Forgetting probe at LR 0.1×: dev 1.15357, +0.036 vs the 0.3× control (seed 1337).

**Pilot decision (dev only, seed 1337).** LR grid on 150k × 1 epoch: 0.03× 1.34580, 0.1× 1.25384, **0.3× 1.21063**, 0.6× 1.22402, 1× 1.25751, so the minimum is inside the grid at 0.3× (`--lr 1.8e-4 --muon-lr 2.4e-4`). Epochs: a second pass over 100k conversations lowers dev loss (0.3×: 1.24692 → 1.21108; 0.1×: 1.29116 → 1.24147), but at a similar token count fresh data is at least as good as repetition (150k × 1 = 116.9M input tokens → 1.21063 vs 100k × 2 = 155.8M → 1.21108). The full train set is 3.1× the 150k pilot, so the final runs use **1 epoch** over all of `data/sft` (≈ 365M input tokens, ≈ 7 h). Caveat: the full run has ≈ 5,575 updates vs 1,771 in the pilot; the LR optimum was not re-measured at that length. Single seed per pilot; differences below ~0.005 are not treated as meaningful.

Measured throughput (pilots): ~15.2k non-padding input tokens/s, padding 18.8%, peak 18.2 GiB allocated / 19.1 GiB reserved, 0 skipped updates; dev evaluation 24.5 s.

## Setup and CPU-only jobs

Not in the runs table above. CPU-only jobs have no GPU (`CUDA_VISIBLE_DEVICES=""`), 8 CPUs, 48 GB. Elapsed times are from `sacct`.

| Date | Job | What | Elapsed | Result |
|---|---|---|---|---|
| 2026-11-27 | 1072426, 1072428 (`srun`) | interactive GPU / `nvidia-smi` check | 0:00:01 each | OK |
| 2026-11-27 | 1072451, 1072452 (`srun`) | interactive env check on a GPU node | 0:00:04, 0:01:22 | FAILED (conda env missing), then OK after env fix |
| 2026-11-27 | 1072453, 1072454, 1072455, 1072457 (`sft_cpu`) | tests / mock / embed / data | 0:00:18, 0:00:03, 0:00:10, 0:00:02 | FAILED: packages missing in env (shadowed by `~/.local`) → env reinstalled, `PYTHONNOUSERSITE=1` |
| 2026-11-27 | 1072462 (`sft_cpu`, STEP=tests) | unit tests | 0:03:17 | FAILED: 2 resume tests (tiny model outside the parameter band) → test fixed |
| 2026-11-27 | 1072463 (mock) | `data/sft_mock` + cache | 0:05:20 | OK |
| 2026-11-27 | 1072464 (embed) | 50B checkpoint SHA + chat-token embeddings | 0:03:21 | OK |
| 2026-11-27 | 1072473 (tests) | unit tests | 0:03:31 | 68/68 OK |
| 2026-11-27 | 1072474 (data) | P1's `data/sft` + cache | 0:23:20 | OK |
| 2026-11-27 | 1072476 (variant) | `data/sft_no_smol-contraints` (not used by the finals) | 0:08:56 | OK |
| 2026-11-28 | 1072713 (decontam) | `data/sft_decontam` + cache | 0:20:59 | OK, `train.jsonl` = P1's |
| 2026-11-28 | 1072714 (variant) | `data/sft_decontam_no_smol-contraints` + cache | 0:09:47 | OK |

## GPU calendar

Who: P2's account, `thesis` partition, 1 × Quadro RTX 6000 per job, times UTC from `sacct`. P3's evaluations ran on P3's own RTX 5070 and need no cluster slot.

| Slot (start → end) | Who | Job(s) | GPUs | Notes |
|---|---|---|---|---|
| 11-27 18:27 → 20:48 | P2 | 1072426, 1072428, 1072451, 1072452 | 1 | interactive env checks (88 s total) |
| 11-27 20:52 → 21:33 | P2 | 1072456 (failed), 1072466 | 1 | GPU checks |
| 11-27 22:11 → 22:34 | P2 | 1072482 → 1072483 | 1 | resume test |
| 11-27 22:11 → 11-28 03:28 | P2 | 1072484, 1072485, 1072497, 1072498, 1072499 (+ 1072486–88 failed at start) | up to 4 | pilots round 1 |
| 11-28 08:43 → 11:43 | P2 | 1072548–1072551 | 4 | pilots round 2 |
| 11-28 21:58 → 11-29 05:39 | P2 | 1072715, 1072717, 1072719 | 3 | final runs, seed 1337 |
| 11-29 11:50 → 11-30 05:13 | P2 | 1072851_1/2, 1072852_1/2, 1072853_1/2 | up to 4 | final runs, seeds 1338/1339 (start delayed by busy nodes) |
| 11-30 07:11 → 14:04 | P2 | 1072854 | 1 | forgetting probe, LR 0.1× |
| 11-30 07:16 → 17:39 | P2 | 1072855–1072858 | 1 | spare segments, 15–56 s each |

## Totals

GPU-hours are summed from the `sacct` Elapsed seconds of every GPU job; the rows above are rounded.

| | Value |
|---|---|
| SFT GPU-hours (all GPU jobs) | **89.81** (323,309 s) |
| of which: checks and env (incl. resume test) | 0.57 |
| of which: pilots (9) | 20.50 |
| of which: final runs, seed 1337 (3) | 20.66 |
| of which: final runs, seeds 1338/1339 (6) | 41.16 |
| of which: forgetting probe LR 0.1× (1) | 6.87 |
| of which: spare segments | 0.05 |
| of which: failed GPU jobs | < 0.01 (1072451, 1072456, 1072486–88) |
| CPU-only job time (8 CPUs, no GPU) | 1.32 h of wall clock (4,744 s, incl. failed jobs) |
| SFT input tokens (non-padding), all pilot and final runs | 4,683,427,884 (pilots 1,052,052,755; finals 1337: 1,088,713,065; seeds 1338/1339: 2,177,426,130; probe: 365,235,934) |
| SFT loss tokens, same runs | 4,036,272,657 (pilots 861,071,225; finals 1337: 958,749,862; seeds: 1,917,499,724; probe: 298,951,846); treatment A counts all targets |
| Not counted exactly | resume test (~234 updates, run deleted), 30-update smoke and overfit-10 on mock data |
| Interruptions / replay | none in pilots or final runs |
| Inherited pretraining (reported separately) | 49,999,872,000 tokens |
