#!/bin/bash
#SBATCH --job-name=rlenv-evalbug
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Evaluate a bug-fix GRPO run on the test splits (final adapter, else the latest checkpoint), then compare.
#   RUN=runs/grpo8b_bugfix MODEL=Qwen/Qwen3-8B BASE=outputs/bugfix/eval/baseline/qwen3-8b sbatch --dependency=afterany:<train> scripts/eval_bugfix_trained.sbatch
cd "${SLURM_SUBMIT_DIR:-.}"
source env.sh   # before set -u: /etc/profile references unset variables
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
RUN=${RUN:-runs/grpo8b_bugfix}; MODEL=${MODEL:-Qwen/Qwen3-8B}; BASE=${BASE:-outputs/bugfix/eval/baseline/qwen3-8b}
NAME=$(basename "$RUN")
AD="$RUN/final"
[ -f "$AD/adapter_config.json" ] || AD=$(ls -d "$RUN"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
echo "adapter: $AD"
[ -n "$AD" ] || { echo "no adapter found"; exit 1; }
OUTD="outputs/bugfix/eval/$NAME/$(basename $AD)"
python -m bugs.run_eval --model "$MODEL" --adapter "$AD" --splits test,test_newbug,test_newtask --n 8 --out "$OUTD" 2>&1 \
  | grep -v -E "Warning|warn\(" | grep -E "generated|verified|^\| (all|test)|Outcomes|Answer|Truncated|Traceback|Error"
python -m bugs.compare "$BASE" "$OUTD" --out "outputs/bugfix/compare/$NAME"
python -m evaluation.analyze curves "$RUN" --out "outputs/bugfix/compare/$NAME" || true
