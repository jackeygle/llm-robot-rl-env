#!/bin/bash
#SBATCH --job-name=rlenv-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Generic evaluation job; all run_eval arguments come from $ARGS, one run per line in $RUNS (";"-separated).
#   RUNS="--model Qwen/Qwen3-4B --n 64 --out outputs/eval/x" sbatch -p gpu-debug --time=00:30:00 scripts/eval_model.sbatch
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repository root
source env.sh   # before set -u: /etc/profile references unset variables
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name --format=csv,noheader
IFS=';' read -ra list <<< "$RUNS"
for args in "${list[@]}"; do
  echo "=== $args"
  python -m ${MODULE:-evaluation.run_eval} $args 2>&1 | grep -v -E "Warning|warn\(" | grep -E "generated|verified|^\| (all|train|heldout|test[a-z_]*) |truncated|Truncated|Outcomes|Answer form|Traceback|Error" || true
done
