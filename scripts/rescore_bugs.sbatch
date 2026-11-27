#!/bin/bash
#SBATCH --job-name=rlenv-rescore
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Re-score saved bug-fix completions with the current verifier / edit rules (CPU only).
cd "${SLURM_SUBMIT_DIR:-.}"
source env.sh
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
for d in $DIRS; do
  echo "=== $d"
  python -m bugs.run_eval --score-only --instances ${INSTANCES:-data/bugfix/instances.jsonl} --splits ${SPLITS:-test,test_newbug,test_newtask} --out $d --workers ${SLURM_CPUS_PER_TASK:-8} | grep -E "^\| (all|test|train)|Outcomes"
done
