#!/bin/bash
# One SFT run segment (resumes automatically from runs/$RUN_NAME/latest.pt). Owner: P2.
# Submit from the repo root, e.g.:
#   RUN_NAME=pilot_lr1e-4 SFT_ARGS="--max-train-conversations 50000 --lr 6e-5 --muon-lr 1e-4" \
#     sbatch slurm/sft_train.sh
# Runs longer than 8 h: chain segments (each resumes; a finished run exits at once):
#   JID=$(RUN_NAME=... SFT_ARGS="..." sbatch --parsable slurm/sft_train.sh)
#   RUN_NAME=... SFT_ARGS="..." sbatch --dependency=afterany:$JID slurm/sft_train.sh
# Job array over seeds (SEED_BASE + task id), e.g. final runs 1337..1339:
#   RUN_NAME=final_control SFT_ARGS="..." sbatch --array=0-2 slurm/sft_train.sh
# SFT_ARGS must be identical for every segment of a run (checked by the trainer).
#SBATCH --job-name=sft_train
#SBATCH --partition=thesis
#SBATCH --time=07:50:00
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

NAME=${RUN_NAME:?set RUN_NAME}
SEED=${SEED:-1337}
if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
  SEED=$(( ${SEED_BASE:-1337} + SLURM_ARRAY_TASK_ID ))
  NAME=${NAME}_seed${SEED}
fi
OUT=runs/$NAME
mkdir -p "$OUT"
echo "run $OUT seed $SEED data ${DATA_DIR:-data/sft} args: $SFT_ARGS"

# exec: Python replaces the shell and receives SIGUSR1 itself.
# shellcheck disable=SC2086
exec python -u sft_train.py --data-dir "${DATA_DIR:-data/sft}" --out-dir "$OUT" --seed "$SEED" $SFT_ARGS
