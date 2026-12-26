#!/bin/bash -l
# Submit both stages with ./submit_task2_combined.sh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --partition=h100
#SBATCH --time=10:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/biai-v2-train-%j.out

set -euo pipefail
umask 077
unset SLURM_EXPORT_ENV
export BIAI_DATA_ROOT=/hnvme/workspace/b271dd13-biai
export BIAI_LOG_DIR="${SLURM_SUBMIT_DIR:?}/logs/${SLURM_JOB_ID:?}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False TRANSFORMERS_VERBOSITY=error
mkdir -p "$BIAI_LOG_DIR"
stage=$1 run=$2 digest=$3
source_archive="$run/${5:-source.tar.gz}"
if [[ ${SLURM_GPUS_ON_NODE:-1} != 1 || ${SLURM_NTASKS:-1} != 1 ]]; then
    echo "Expected a single Slurm task with one GPU" >&2
    exit 2
fi
local_tmp=$(realpath "${TMPDIR:?}")
case "$local_tmp/" in /tmp/*|/scratch/*|/scratchssd/*) ;; *) exit 2 ;; esac
[[ $(stat -c %d "$local_tmp") != "$(stat -c %d "$BIAI_DATA_ROOT")" ]]
printf '%s  %s\n' "$digest" "$source_archive" | sha256sum --check
code=$(mktemp -d "$local_tmp/biai-code-XXXXXX")
tar -xzf "$source_archive" -C "$code"
cd "$code"
echo "[combined] $stage, run $run, source SHA-256 $digest"
nvidia-smi --query-gpu=timestamp,index,uuid,name,memory.used,memory.total,utilization.gpu,utilization.memory \
    --format=csv,nounits --loop=15 > "$BIAI_LOG_DIR/gpu-vram-$SLURM_JOB_ID.csv" 2>&1 &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT

if [[ "$stage" == pretrain || "$stage" == both ]]; then
    bash containers/python.sh -u train_task2_combined.py pretrain "$run"
    [[ "$stage" == both ]] || exit 0
    bert_job=$SLURM_JOB_ID
elif [[ "$stage" == task2 ]]; then
    bert_job=${4:?missing BERT job ID}
else
    exit 2
fi

if [[ "$stage" == task2 || "$stage" == both ]]; then
    # Both processes inherit the same single device. Each has a private
    # temporary directory, log and output archive, including during evaluation.
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    workers=()
    for platform in x64 arm64; do
        bash containers/python.sh -u train_task2_combined.py "$platform" "$run" "$bert_job" &
        workers+=("$!")
    done
    status=0
    for worker in "${workers[@]}"; do
        wait "$worker" || status=$?
    done
    exit "$status"
fi
