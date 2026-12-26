#!/bin/bash -l
# From the repository root, submit with sbatch audit_task2.sh
#SBATCH --job-name=biai-audit2
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=00:55:00
#SBATCH --export=NONE
#SBATCH --output=logs/biai-audit2-%j.out

set -euo pipefail
umask 077
unset SLURM_EXPORT_ENV
cd "${SLURM_SUBMIT_DIR:?use sbatch from the repository root}"
export BIAI_DATA_ROOT=/hnvme/workspace/b271dd13-biai
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
./containers/python.sh -u audit_task2.py "$@"
