#!/bin/bash
#SBATCH --job-name=rlenv-evalckpt
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Evaluate one adapter checkpoint:  CKPT=runs/x/checkpoint-25 TASKS=all OUT=... sbatch scripts/eval_ckpt.sbatch
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repository root
source env.sh
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
python -m evaluation.run_eval --model "${MODEL:-Qwen/Qwen3-4B}" --adapter "$CKPT" --tasks "${TASKS:-all}" --n 8 --eager --out "$OUT" 2>&1 | grep -v -E "Warning|warn\(" | tail -40
