#!/bin/bash
#SBATCH --job-name=rlenv-genbugs
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# Generate the bug-fixing task instances (CPU only).
cd "${SLURM_SUBMIT_DIR:-.}"
source env.sh   # before set -u: /etc/profile references unset variables
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
python -m bugs.generate --out ${OUT:-data/bugfix} --n-per-pair ${N:-24} --j-start ${J0:-0} --workers ${SLURM_CPUS_PER_TASK:-8}
