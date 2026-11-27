#!/bin/bash
#SBATCH --job-name=rlenv-rssft
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Rejection sampling from a teacher (default: Qwen3-8B, thinking) -> SFT warm-start of the student.
#   TEACHER=Qwen/Qwen3-8B STUDENT=Qwen/Qwen3-4B N=32 sbatch -p gpu-h100-80g scripts/rs_sft.sbatch
cd "${SLURM_SUBMIT_DIR:-.}"
source env.sh   # before set -u: /etc/profile references unset variables
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
TEACHER=${TEACHER:-Qwen/Qwen3-8B}; STUDENT=${STUDENT:-Qwen/Qwen3-4B}; N=${N:-32}
DATA=${DATA:-data/rs_$(basename $TEACHER | tr A-Z a-z)_thinking}; SFT_OUT=${SFT_OUT:-runs/sft_$(basename $STUDENT | tr A-Z a-z)}
python -m rl.rejection_sample --model "$TEACHER" --thinking --n "$N" --out "$DATA" 2>&1 | grep -v -E "Warning|warn\("
python -m rl.train_sft --model "$STUDENT" --data "$DATA/sft.jsonl" --out "$SFT_OUT" 2>&1 | grep -v -E "Warning|warn\(" | grep -E "SFT examples|'loss'|train_runtime|saved|Error|Traceback"
