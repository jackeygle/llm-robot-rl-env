#!/bin/bash
#SBATCH --job-name=rlenv-evaltrained
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Evaluate a GRPO run (final adapter, else the last checkpoint, plus a mid-run checkpoint) on the
# same test maps as the baseline, then write the comparison, training curves and failure analysis.
#   RUN=runs/grpo_qwen3-4b MODEL=Qwen/Qwen3-4B BASE=outputs/eval/baseline/qwen3-4b sbatch --dependency=afterany:<train job> scripts/eval_after_train.sbatch
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repository root
source env.sh   # before set -u: /etc/profile references unset variables
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=${RUN:-runs/grpo_qwen3-4b}; MODEL=${MODEL:-Qwen/Qwen3-4B}; BASE=${BASE:-outputs/eval/baseline/qwen3-4b}
NAME=$(basename "$RUN")
FINAL="$RUN/final"
[ -f "$FINAL/adapter_config.json" ] || FINAL=$(ls -d "$RUN"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
MID=$(ls -d "$RUN"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | awk 'NR==3')   # third checkpoint (step 75 with save_steps 25)
echo "final adapter: $FINAL   mid checkpoint: ${MID:-none}"
python -m evaluation.run_eval --model "$MODEL" --adapter "$FINAL" --n 8 --eager --out "outputs/eval/$NAME/final" 2>&1 | grep -v -E "Warning|warn\(" | tail -30
if [ -n "${MID:-}" ] && [ "$MID" != "$FINAL" ]; then
  python -m evaluation.run_eval --model "$MODEL" --adapter "$MID" --n 8 --eager --out "outputs/eval/$NAME/$(basename $MID)" 2>&1 | grep -v -E "Warning|warn\(" | tail -8
fi
python -m evaluation.analyze compare "$BASE" "outputs/eval/$NAME/final" --out "outputs/step6/$NAME"
python -m evaluation.analyze curves "$RUN" --out "outputs/step6/$NAME"
python -m evaluation.analyze failures "outputs/eval/$NAME/final" --out "outputs/step6/$NAME" > /dev/null
