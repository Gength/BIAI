#!/bin/bash -l
# From the repository root, run sbatch task2_clean.sh
#SBATCH --job-name=biai-clean
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=00:20:00
#SBATCH --export=NONE
#SBATCH --output=logs/biai-clean-%j.out

set -euo pipefail
unset SLURM_EXPORT_ENV
umask 077
cd "${SLURM_SUBMIT_DIR:?use sbatch from the repository root}"
export BIAI_DATA_ROOT=/hnvme/workspace/b271dd13-biai
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
./containers/python.sh -u task2_clean.py "$@"
