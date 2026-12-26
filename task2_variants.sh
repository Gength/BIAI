#!/bin/bash -l
#SBATCH --job-name=biai-variants
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --time=00:50:00
#SBATCH --export=NONE
#SBATCH --output=logs/biai-variants-%j.out
set -euo pipefail
umask 077
unset SLURM_EXPORT_ENV
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
export BIAI_DATA_ROOT=/hnvme/workspace/b271dd13-biai
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
./containers/python.sh -u task2_variants.py
