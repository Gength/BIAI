#!/bin/bash -l
# Synthetic one-step worst cases for the three GPU training stages, run
# linearly inside a single job (one GPU, stages in sequence, no job array).
# Submit from the repository root:
#   sbatch tests/stress_gpu_stages.sh
#SBATCH --job-name=biai-stress
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
# GPU jobs receive 175G host RAM per GPU automatically; --mem is rejected.
#SBATCH --gres=gpu:h100:1
#SBATCH --partition=h100
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/biai-stress-%j.out

unset SLURM_EXPORT_ENV
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?submit this job from the repository root}"
if [[ ! -f pyproject.toml || ! -f tests/stress_gpu_stages.sh ]]; then
    echo "submit with: cd <BIAI>; sbatch tests/stress_gpu_stages.sh" >&2
    exit 2
fi

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export TRANSFORMERS_VERBOSITY="error"
export BIAI_DATA_ROOT="/hnvme/workspace/b271dd13-biai"

STRESS_LOG_DIR="$SLURM_SUBMIT_DIR/logs"
mkdir -p "$STRESS_LOG_DIR"
RESOURCE_LOG="$STRESS_LOG_DIR/gpu-vram-${SLURM_JOB_ID}.csv"
nvidia-smi \
    --query-gpu=timestamp,index,uuid,name,memory.used,memory.total,utilization.gpu,utilization.memory \
    --format=csv,nounits --loop=15 > "$RESOURCE_LOG" 2>&1 &
MONITOR_PID=$!
cleanup_monitor() {
    if kill -0 "$MONITOR_PID" 2>/dev/null; then
        kill "$MONITOR_PID" 2>/dev/null || true
        wait "$MONITOR_PID" 2>/dev/null || true
    fi
}
trap cleanup_monitor EXIT INT TERM

run_stage() {
    local stage="$1"
    shift
    echo "[stress] === $stage ==="
    echo "[stress] allocation=${SLURM_CPUS_PER_TASK}CPU/automatic-175G-RAM/1GPU"
    echo "[stress] VRAM monitor=$RESOURCE_LOG"
    if ! "$@"; then
        echo "[stress] FAILED $stage" >&2
        exit 1
    fi
    echo "[stress] done $stage"
}

run_stage pretrain ./containers/python.sh tests/stress_gpu_pretrain_batch.py
run_stage task1 ./containers/python.sh tests/stress_gpu_batch.py --nodes 1000 --pairs 10
run_stage task2 ./containers/python.sh tests/stress_gpu_task2_batch.py --nodes 1000 --graphs 10
