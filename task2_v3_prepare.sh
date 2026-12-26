#!/bin/bash -l
#SBATCH --job-name=biai-v3-prep
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=00:28:00
#SBATCH --export=NONE
#SBATCH --output=logs/biai-v3-prep-%j.out
set -euo pipefail
umask 077
unset SLURM_EXPORT_ENV
cd "${SLURM_SUBMIT_DIR:?}"
export BIAI_DATA_ROOT=/hnvme/workspace/b271dd13-biai
export BIAI_LOG_DIR="$PWD/logs/${SLURM_JOB_ID:?}"
mkdir -p "$BIAI_LOG_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
phase=$1 run=$2 digest=$3
local_tmp=$(realpath "${TMPDIR:?}")
case "$local_tmp/" in /tmp/*|/scratch/*|/scratchssd/*) ;; *) exit 2 ;; esac
[[ $(stat -c %d "$local_tmp") != "$(stat -c %d "$BIAI_DATA_ROOT")" ]]
archive="$run/${4:-source.tar.gz}"
printf '%s  %s\n' "$digest" "$archive" | sha256sum --check
code=$(mktemp -d "$local_tmp/biai-v3-code-XXXXXX")
tar -xzf "$archive" -C "$code"
cd "$code"
if [[ $phase == index || $phase == all ]]; then
    bash containers/python.sh -u task2_v3_index.py "$run"
fi
if [[ $phase == build || $phase == all ]]; then
    bash containers/python.sh -m unittest discover -s tests -p 'test_*.py' -v
    bash containers/python.sh -u task2_v3_data.py "$run"
    bash containers/python.sh -u task2_v3_check.py "$run"
elif [[ $phase != index ]]; then
    exit 2
fi
