#!/bin/bash
# CPU-only job (no GPU): data, caches, embedding inspection, unit tests. Owner: P2.
# Submit from the repo root:   STEP=<step> sbatch slurm/sft_cpu.sh
#   STEP=tests     repo checks + all unit tests (incl. tests/test_sft_train.py)
#   STEP=mock      build data/sft_mock and its token cache
#   STEP=data      P1's real data (python -m sft.prepare_sft_data) + token cache
#   STEP=variant   treatment B data: data/sft_no_smol-contraints (train filtered, dev/test identical)
#   STEP=cache     token cache only for DATA_DIR (default data/sft)
#   STEP=embed     inspect chat-token embeddings of the 50B checkpoint
#SBATCH --job-name=sft_cpu
#SBATCH --partition=thesis
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) - $(date) - STEP=${STEP:?set STEP}"
source /etc/anaconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-miniple}"
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1 HF_HOME=/data1/$USER/hf_cache
export PYTHONNOUSERSITE=1  # ignore ~/.local packages that would shadow the conda env
export CUDA_VISIBLE_DEVICES=""  # CPU job: never touch the (other users') GPUs of the node
echo "python: $(which python)"
git log -1 --format='commit %H' && git status --short

case "$STEP" in
  tests)
    python3 scripts/check_starter.py
    python3 scripts/verify_artifacts.py --checkpoints none
    python -m unittest discover -s tests -v ;;
  mock)
    python -m sft.make_mock_data --out-dir data/sft_mock
    python -u sft_train.py --data-dir data/sft_mock --prepare-cache-only ;;
  data)
    python -m sft.prepare_sft_data
    python -u sft_train.py --data-dir data/sft --prepare-cache-only ;;
  variant)
    # treatment B: train without smol-contraints, dev/test byte-identical to data/sft
    python -m sft.make_train_variant --src data/sft --exclude-source smol-contraints
    python -u sft_train.py --data-dir data/sft_no_smol-contraints --prepare-cache-only ;;
  cache)
    python -u sft_train.py --data-dir "${DATA_DIR:-data/sft}" --prepare-cache-only ;;
  embed)
    python3 scripts/verify_artifacts.py --checkpoints 50b
    python -m sft.inspect_chat_embeddings --out runs/checks/chat_embeddings_50b.json ;;
  *) echo "unknown STEP=$STEP"; exit 2 ;;
esac
echo "done $(date)"
