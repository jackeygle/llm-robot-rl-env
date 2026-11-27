#!/bin/bash
#SBATCH --job-name=rlenv-grpobug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# GRPO on the bug-fixing environment, trained only on "learnable" train instances: those the base
# model fixed in some but not all of its probe samples (PROBE = run_eval output on the train split).
#   MODEL=Qwen/Qwen3-8B PROBE=outputs/bugfix/eval/train_probe/qwen3-8b OUT=runs/grpo8b_bugfix sbatch -p gpu-h200-141g-m scripts/grpo_bugfix.sbatch
cd "${SLURM_SUBMIT_DIR:-.}"
source env.sh   # before set -u: /etc/profile references unset variables
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL=${MODEL:-Qwen/Qwen3-8B}; PROBE=${PROBE:-outputs/bugfix/eval/train_probe/qwen3-8b}; OUT=${OUT:-runs/grpo8b_bugfix}
mkdir -p "$OUT"
python - "$OUT/keep_ids.txt" $PROBE <<'PY'
import json, sys
from collections import defaultdict
by = defaultdict(list)
for d in sys.argv[2:]:  # one or more probe directories
    for l in open(d + "/results.jsonl"):
        r = json.loads(l); by[r["task_id"]].append(r["passed"])
keep = sorted(i for i, v in by.items() if 0 < sum(v) < len(v))
always = sum(all(v) for v in by.values()); never = sum(not any(v) for v in by.values())
open(sys.argv[1], "w").write("\n".join(keep) + "\n")
print(f"probe: {len(by)} train instances -> learnable {len(keep)}, always fixed {always}, never fixed {never}", flush=True)
PY
python -m rl.train_grpo --env bugfix --model "$MODEL" --out "$OUT" --keep-ids "$OUT/keep_ids.txt" \
    --instances ${INSTANCES:-data/bugfix/instances.jsonl} \
    --max-steps ${STEPS:-120} --lr ${LR:-2e-5} --temperature ${TEMP:-1.0} --max-completion 1024 \
    --micro-batch ${MICRO:-2} --vllm-mem ${VLLM_MEM:-0.30} --save-steps 20 --use-vllm
