#!/bin/bash
#SBATCH --job-name=rlenv-speed
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
# Rollout throughput vs number of worker processes on a compute node.
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repository root
source env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
lscpu | grep "Model name"
python -m bench.speed --episodes 1024 --workers 1 2 4 8 16
