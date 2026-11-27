#!/bin/bash
#SBATCH --job-name=rlenv-grpo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# GRPO + LoRA training. Settings via env vars, e.g.
#   MODEL=Qwen/Qwen3-1.7B STEPS=150 OUT=runs/grpo_qwen3-1.7b VLLM=1 sbatch -p gpu-h100-80g scripts/grpo.sbatch
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repository root
source env.sh   # before set -u: /etc/profile references unset variables
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL=${MODEL:-Qwen/Qwen3-1.7B}; STEPS=${STEPS:-150}; OUT=${OUT:-runs/grpo}
EXTRA=${EXTRA:-}
if [ "${VLLM:-1}" = "1" ]; then
  python -m rl.train_grpo --model "$MODEL" --max-steps "$STEPS" --out "$OUT" --use-vllm $EXTRA
  status=$?
  if [ $status -ne 0 ] && [ "${FALLBACK:-1}" = "1" ]; then
    echo "### vLLM colocate run failed (exit $status); retrying with transformers generation"
    python -m rl.train_grpo --model "$MODEL" --max-steps "$STEPS" --out "${OUT}_hf" $EXTRA
  fi
else
  python -m rl.train_grpo --model "$MODEL" --max-steps "$STEPS" --out "$OUT" $EXTRA
fi
