#!/bin/bash -l
# Read-only diagnostics. Use submit_task2_gap.sh for all stages.
#SBATCH --job-name=biai-gap
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --time=00:28:00
#SBATCH --export=NONE
#SBATCH --output=logs/biai-gap-%j.out
set -euo pipefail
umask 077
unset SLURM_EXPORT_ENV
cd "${SLURM_SUBMIT_DIR:?}"
export BIAI_DATA_ROOT=/hnvme/workspace/b271dd13-biai
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ $1 == predict ]]; then
    shift
    ./containers/python.sh -u task2_gap.py "$@" --workers "$((SLURM_CPUS_PER_TASK-8))"
elif [[ $1 == overlap ]]; then
    shift
    ./containers/python.sh -u task2_gap_overlap.py "$@" --workers "$((SLURM_CPUS_PER_TASK-8))"
elif [[ $1 == operands ]]; then
    shift
    ./containers/python.sh -u task2_gap_operands.py "$@" --workers "$((SLURM_CPUS_PER_TASK-8))"
else
    ./containers/python.sh -u task2_gap_report.py "$@" --workers "$((SLURM_CPUS_PER_TASK-8))"
fi
