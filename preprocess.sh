#!/bin/bash -l
# From the repository root, run sbatch preprocess.sh
#SBATCH --job-name=biai-prep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --partition=cpu
#SBATCH --time=24:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/biai-prep-%j.out

set -euo pipefail
unset SLURM_EXPORT_ENV
cd "${SLURM_SUBMIT_DIR:?submit from the repository root with sbatch}"
export BIAI_DATA_ROOT=/hnvme/workspace/b271dd13-biai
export BIAI_LOG_DIR="$PWD/logs/$SLURM_JOB_ID"
mkdir -p "$BIAI_LOG_DIR"
# The CPU partition assigns RAM per core. Two NUMA domains give the 32
# independent CFG workers the same host-memory budget as the GPU jobs.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
./containers/python.sh -u cluster_pipeline.py --until split "$@"
