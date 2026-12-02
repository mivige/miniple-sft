#!/bin/bash
# GPU correctness/sizing checks on the real 50B model (~30-45 min). Owner: P2.
# Submit from the repo root:   sbatch slurm/sft_gpu_checks.sh
# Needs: data/sft_mock (STEP=mock), baselines/50b/final_l3_mix.pt (verified).
#SBATCH --job-name=sft_gpu_checks
#SBATCH --partition=thesis
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) - $(date) - CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi || true
source /etc/anaconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-miniple}"
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1 HF_HOME=/data1/$USER/hf_cache
export PYTHONNOUSERSITE=1  # ignore ~/.local packages that would shadow the conda env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less fragmentation (peak ~20 of 22.5 GiB)
echo "python: $(which python)"
git log -1 --format='commit %H' && git status --short
DATA=${DATA_DIR:-data/sft_mock}
CHK=runs/checks/$SLURM_JOB_ID
mkdir -p "$CHK"

# 1-4: fp16 vs fp32, padding invariance, Newton-Schulz fp16, memory/throughput
python -u -m sft.gpu_checks --data-dir "$DATA" --out "$CHK/gpu_checks.json"

# Base-model dev assistant-token loss (for the cross-check with P3's evaluator)
python -u sft_train.py --data-dir "$DATA" --eval-only --eval-output "$CHK/base_dev_loss.json"

# Overfit: 10 conversations, 60 epochs, one update per epoch, constant LR -> loss close to 0
python -u sft_train.py --data-dir "$DATA" --out-dir "$CHK/overfit10" \
  --max-train-conversations 10 --epochs 60 --tokens-per-update 1000000 \
  --lr 3e-4 --muon-lr 1e-3 --warmup-frac 0 --cooldown-frac 0 \
  --eval-interval 0 --eval-conversations 10 --log-interval 5

# Smoke: 30 updates on the mock with the default recipe (logging, eval, checkpoint, final save)
python -u sft_train.py --data-dir "$DATA" --out-dir "$CHK/smoke" \
  --tokens-per-update 8192 --epochs 3 --max-steps 30 --eval-interval 10 --log-interval 5
python -u sft_train.py --data-dir "$DATA" --eval-only \
  --eval-checkpoint "$CHK/smoke/final.pt" --eval-output "$CHK/smoke_dev_loss.json"
echo "done $(date); results in $CHK"
