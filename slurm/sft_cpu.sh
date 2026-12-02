#!/bin/bash
# CPU-only job (no GPU): data, caches, embedding inspection, unit tests. Owner: P2.
# Submit from the repo root:   STEP=<step> sbatch slurm/sft_cpu.sh
#   STEP=tests     repo checks + all unit tests (incl. tests/test_sft_train.py)
#   STEP=mock      build data/sft_mock and its token cache
#   STEP=data      P1's real data (python -m sft.prepare_sft_data) + token cache
#   STEP=decontam  P1/P3 decontamination: data/sft -> data/sft_decontam (train filtered, dev/test
#                  identical), checks the frozen match file and P1's train SHA256, builds the cache
#   STEP=variant   treatment B data: ${SRC:-data/sft}_no_smol-contraints (train filtered, dev/test identical)
#                  e.g. STEP=variant SRC=data/sft_decontam sbatch slurm/sft_cpu.sh
#   STEP=cache     token cache only for DATA_DIR (default data/sft)
#   STEP=embed     inspect chat-token embeddings of the 50B checkpoint
#   STEP=plots     loss curves of pilots and final runs -> runs/plots/ (from metrics.jsonl)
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
  decontam)
    # frozen match file (P3) and P1's filtered train must be reproduced exactly
    echo "bb4132f3dda608edc51b83f2dc15179b1820079b5cb3ba24a82fb53bd250c4dc  sft/eval_sets/decontam_ngrams.json" | sha256sum -c
    python -m sft.eval_decontam --src data/sft --out data/sft_decontam
    echo "ed5e4b27b224695f6548fa55147f23a30d73ad57c11f2d0a624a5e8774aa241e  data/sft_decontam/train.jsonl" | sha256sum -c
    sha256sum data/sft_decontam/manifest.json  # P1: 3a582ba8cb7c79e8e7410968144489d8263ce3f2217cec7de31b2132c8a1a3a2
    python -u sft_train.py --data-dir data/sft_decontam --prepare-cache-only ;;
  variant)
    # treatment B: train without smol-contraints, dev/test byte-identical to the source
    SRC=${SRC:-data/sft}
    python -m sft.make_train_variant --src "$SRC" --out "${SRC}_no_smol-contraints" --exclude-source smol-contraints
    python -u sft_train.py --data-dir "${SRC}_no_smol-contraints" --prepare-cache-only ;;
  cache)
    python -u sft_train.py --data-dir "${DATA_DIR:-data/sft}" --prepare-cache-only ;;
  embed)
    python3 scripts/verify_artifacts.py --checkpoints 50b
    python -m sft.inspect_chat_embeddings --out runs/checks/chat_embeddings_50b.json ;;
  plots)
    python -m sft.plot_curves --runs-dir runs --out-dir runs/plots ;;
  *) echo "unknown STEP=$STEP"; exit 2 ;;
esac
echo "done $(date)"
