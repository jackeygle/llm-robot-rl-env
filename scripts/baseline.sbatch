#!/bin/bash
#SBATCH --job-name=rlenv-baseline
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Baseline: Qwen3 1.7B / 4B / 8B (non-thinking), 18 tasks x 8 samples, verified on test-split maps.
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repository root
source env.sh   # before set -u: /etc/profile references unset variables
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for size in ${MODELS:-1.7B 4B 8B}; do
  echo "=== Qwen3-$size"
  python -m evaluation.run_eval --model Qwen/Qwen3-$size --n 8 --eager \
      --out ${OUTROOT:-outputs/eval/baseline}/qwen3-${size,,} 2>&1 | grep -v -E "Warning|warn\(" || true
done
