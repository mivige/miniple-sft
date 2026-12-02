# SFT trainer (Track E, P2)

`sft_train.py` fine-tunes the supplied 50B base model on chat data in the
`messages` JSONL format produced by P1 (`sft/prepare_sft_data.py`). It is a new
script: the pretraining trainer is not modified; it reuses `model.py`,
`muon.py` (`MuonAdamW` groups) and `train.wsd_lr` / `train.autocast_context`.

Status: **implemented, not yet run.** Every number in this file that is not a
design value must come from a cluster run recorded in `docs/SFT_LEDGER.md`.

## Files

| File | Purpose |
|---|---|
| `sft_train.py` | Trainer, `--eval-only` scorer, `--prepare-cache-only` |
| `sft/sft_data.py` | Data checks against `manifest.json`, render cache, update plan, length bucketing, collation |
| `sft/make_mock_data.py` | 160/40/40 mock conversations from smol-smoltalk (same pinned revision as P1), about half multi-turn |
| `sft/inspect_chat_embeddings.py` | Norms of special-token rows (ids 32759–32767) in the 50B checkpoint |
| `sft/gpu_checks.py` | FP16 vs FP32 loss, FP16 padding invariance, FP16 Newton–Schulz, memory/throughput |
| `tests/test_sft_train.py` | CPU correctness checks (tiny model) |
| `slurm/sft_cpu.sh`, `slurm/sft_gpu_checks.sh`, `slurm/sft_train.sh` | SLURM jobs for the department cluster (`docs/CLUSTER.md`) |
| `muon.py` | One change: `NS_CUDA_DTYPE` (default BF16, unchanged behaviour); the trainer sets FP16 on pre-Ampere GPUs |

## Design decisions

| Topic | Decision | Why |
|---|---|---|
| Starting point | Load **only** `model` and `model_config` from `baselines/50b/final_l3_mix.pt`; SHA256 checked against `baselines/manifest.json` (`957249a4…7898`). Optimizer, schedule, RNG and loader state are discarded. | Track E: a fresh optimizer and schedule from the pretrained weights. |
| Full FT vs adapters | **Full fine-tuning**, every parameter trainable, no adapters: total = trainable = 146,496,016 (inside 131,846,415–161,145,617). | Fits easily in 24 GB; the output checkpoint has exactly the base format, so P3 loads it like the base model; chat-token embeddings stay trainable automatically. Adapters remain a possible ablation, not the default. |
| Sequence cut | `x = ids[:-1]`, `y = ids[1:]`, loss where `mask[1:] == 1` (P1's convention). `len(ids) ≤ 2048` → ≤ 2047 input positions. | Answer to P1: we feed `ids[:-1]`, not the full `ids`. |
| Batching | One conversation per row, right padding, **no packing**. An update's conversations are chosen first (seeded shuffle per epoch, filled until ≥ `--tokens-per-update` non-padding input tokens), then sorted by length and cut into microbatches with rows × padded length ≤ `--microbatch-tokens` (padded length rounded to 64). | No attention across conversations; padding is small because bucketing happens inside each update; changing the microbatch size does not change which conversations share an update. |
| Padding | Padding is to the right of every real token, so causal attention never lets a real token see it; padding positions are never loss positions. | Tested: loss and gradients identical alone / padded / with a batchmate. |
| Loss normalization | Update loss = Σ CE over loss positions of all microbatches / number of loss positions of the **whole update**. Each microbatch backpropagates `sum_CE / N_update`. | Every assistant token has the same weight; accumulation = one big batch (tested). Not a per-microbatch or per-conversation mean. |
| Empty mask | An update with 0 loss positions raises `EmptyLossMaskError` before any backward; data loading rejects any conversation with an all-zero mask; a microbatch with 0 loss positions is skipped (it contributes exactly 0). | Explicit failure instead of a silent NaN or a no-op step. |
| Chat-token embeddings | `--chat-token-init mean` (default; `keep` = untouched): before the first update, rows 32760–32763 (`user_start/end`, `assistant_start/end`) of the token embedding and of the PLE table are set to mean(ordinary rows) + N(0, (0.1 · per-dimension std)²), seeded by `--seed`. Rows before/after are logged in `train.log` and `metadata.json` (`chat_init_report`). | `sft/inspect_chat_embeddings.py` on the 50B checkpoint (job 1072464): the 8 unused special tokens have nearly identical token rows (norm ≈ 5.44 each, cosine 0.92 to the mean row; ordinary rows 3.20 ± 0.65) and PLE rows still at init norm (≈ 0.68 vs 14.08 ± 1.71); `<\|bos\|>` is trained (2.43 / 12.56). Mean init keeps their tied output logits at an average level; the noise makes the four tokens distinct. Decided by the team (P2), 2026-11-27. |
| Loss modes | `--loss-on assistant` (default) or `all` (every non-padding target, prompts included). Dev loss is **always** assistant-token loss, so the two modes are compared on the same metric. | Available for the response-only vs all-token ablation, if that is the one chosen. |
| Optimizer | `MuonAdamW` from `muon.py`: Muon for hidden matrices (`--muon-lr`), AdamW for embeddings, norms, sinks (`--lr`). Defaults 8e-5 / 6e-5 (0.1× pretraining peaks), Muon weight decay 0, β = (0.9, 0.95), clip 1.0. | Same parameter groups as pretraining; LR to be chosen by pilots on dev. |
| Schedule | `train.wsd_lr`: linear warmup (`--warmup-frac`, default 2% of updates) → constant → linear decay to 0 over the last `--cooldown-frac` (default 30%). Saved in `config.json` and the checkpoints. | Fresh schedule; fractions make pilots of different length comparable. |
| Precision | Turing (RTX 6000, sm_75): FP16 autocast + `GradScaler`; FP32 master weights; Newton–Schulz in FP16; SDPA attention (no FlashAttention-2). On sm_80+ BF16 and FlashAttention are used automatically. | `docs/CLUSTER.md`. FP16 loss vs FP32 is measured by `sft/gpu_checks.py` before any pilot. Updates skipped by the scaler (overflow) are counted. |
| Tokens | Logged separately: non-padding input tokens (`len(ids) − 1` per conversation), loss tokens, padded positions, conversations, skipped updates, replayed updates/tokens after a hard kill. | `docs/PROTOCOL.md`, *What counts as a token*. P1's manifest counts `len(ids)` (one more per conversation). |

## Outputs (`runs/<name>/`)

- `config.json` – run fingerprint and the spec it hashes (data/manifest hashes, base hash, chat-template hash, every hyperparameter, seed, dtype), git commit and diff hash, args.
- `metrics.jsonl` – `start`, `train` (train loss, LR, grad norm, skipped updates, loss scale, tokens/s, padding fraction, cumulative conversations / input tokens / loss tokens / padded positions, peak allocated/reserved GiB, elapsed s, ETA), `dev` (assistant-token loss), `epoch_end`, `preempted`, `replay`, `complete`.
- `train.log`, `git_diff_<hash>.patch` (when the tree is dirty).
- `latest.pt` – full resume state (weights, optimizer, scaler, counters, RNG, fingerprint), atomic, every `--save-every-minutes` and on SIGUSR1/SIGTERM; deleted after the final save unless `--keep-latest`.
- `final.pt` – `{"model", "model_config", "sft"}`: weights and the **unchanged base config** (loads with `MiniPLEConfig.from_checkpoint` + `load_state_dict(strict=True)`, like the supplied checkpoints), plus metadata. `final.pt.sha256`, `metadata.json` (status, hashes, counters, inventory, schedule, final dev loss).
- optional `epoch<k>.pt` (model only) with `--save-epoch-checkpoints`.

Resume safety: the run directory is locked (`run.lock`); restarting with a
different configuration, data, base or code fails (code changes need
`--allow-code-change`, recorded). A finished run exits immediately, so chained
jobs are harmless.

## Running on the cluster

All commands from the repo root on the submitter; jobs run on compute nodes.

### Once: environment and storage

Run one line at a time and stop at the first error. If a pip install ever ran
outside the env (`pip show torch` -> `~/.local/...`), rename
`~/.local/lib/python3.12` first: user-site packages shadow the env's packages.

```bash
# conda env with Python 3.12 and a Turing-compatible torch (no flash-attn / liger on Turing)
source /etc/anaconda3/etc/profile.d/conda.sh
# the system config points conda's package cache to /home/guest/conda_pkgs (not writable):
mkdir -p /data1/$USER/conda/pkgs $HOME/.conda/envs
conda config --add pkgs_dirs /data1/$USER/conda/pkgs
conda config --add envs_dirs $HOME/.conda/envs
conda create -n miniple python=3.12 -y
conda activate miniple
which python            # must be ~/.conda/envs/miniple/bin/python, NOT /etc/anaconda3/bin/python
export PYTHONNOUSERSITE=1   # same as the jobs: ignore ~/.local
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__file__)"   # must be under .conda/envs/miniple/

# GPU check on a compute node (the submitter has no GPU, so there the arch list is empty)
srun --partition=thesis --time=00:10:00 --mem=8G --cpus-per-task=2 --gres=gpu:1 \
  bash -c 'source /etc/anaconda3/etc/profile.d/conda.sh && conda activate miniple && python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"'
# must print True, Quadro RTX 6000 and a list containing sm_75

# heavy files on /data1 (data/ and runs/ are git-ignored)
mkdir -p /data1/$USER/miniple/{data,runs} logs
ln -s /data1/$USER/miniple/data data
ln -s /data1/$USER/miniple/runs runs

# 50B checkpoint (network, submitter) and verification
python3 scripts/download_checkpoints.py --checkpoint 50b
python3 scripts/verify_artifacts.py --checkpoints 50b
```

### Checks, in order

```bash
STEP=tests sbatch slurm/sft_cpu.sh      # all unit tests incl. tests/test_sft_train.py
STEP=mock  sbatch slurm/sft_cpu.sh      # data/sft_mock + cache
STEP=embed sbatch slurm/sft_cpu.sh      # chat-token embeddings -> runs/checks/chat_embeddings_50b.json
sbatch slurm/sft_gpu_checks.sh          # GPU checks, base dev loss, overfit-10, 30-update smoke
STEP=data  sbatch slurm/sft_cpu.sh      # P1's real data + cache (then compare SHA256 with P1's manifest)
```

Quick interactive test (`docs/CLUSTER.md` §8):
`srun --partition=thesis --time=01:00:00 --mem=32G --cpus-per-task=8 --gres=gpu:1 --pty bash`,
then `python -u sft_train.py --data-dir data/sft_mock --out-dir runs/try --max-steps 20 --tokens-per-update 8192`.

### Pilots and final runs

```bash
RUN_NAME=<name> SFT_ARGS="<options>" sbatch slurm/sft_train.sh
```
(`DATA_DIR=` to change data, `sbatch --array=0-2` for seeds 1337–1339, `--dependency=afterany:$JID` to chain segments.)

## Open points (to decide with the team)

- Ablation for the final control/treatment pair (response-only vs all-token loss is implemented as `--loss-on`; the smol-constraints data ablation needs only a second data directory).
- GPU-hour budget, pilot grid and epochs (after measuring throughput in the smoke run).
- Handling of the chat-token embeddings, after `STEP=embed`.
