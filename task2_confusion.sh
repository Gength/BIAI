#!/bin/bash -l
# From the project root, submit with sbatch task2_confusion.sh
#SBATCH --job-name=biai-val-o23
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --time=00:25:00
#SBATCH --export=NONE
#SBATCH --output=logs/biai-val-o23-%j.out

set -euo pipefail
umask 077
unset SLURM_EXPORT_ENV
cd "${SLURM_SUBMIT_DIR:?use sbatch from the repository root}"
export BIAI_DATA_ROOT=/hnvme/workspace/b271dd13-biai
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
./containers/python.sh -u task2_confusion.py --workers 80 "$@"
