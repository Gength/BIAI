#!/bin/bash -l
# ============================================================
# 一键全流程训练（Order-Matters 复现）
#
# 自动执行：normalize → split → 预训练(10ep) → Task1 微调(O2/O3)
#           → 全池评估 → Task2 分类(x64/arm64) → 评估 → 汇总
#
# Dataset-1.zip 留在工作区，作业在节点 TMPDIR 中解压和处理。
# 每阶段完成后将结果压缩到工作区 archives/，下次作业先恢复归档。
# 幂等设计：已完成阶段自动跳过（断点续跑）；预训练重跑后，
# 所有下游阶段（微调/评估/Task2）按时间戳自动重跑。
# 中断后重新执行本脚本即可从断点继续。
#
# 用法：
#   mkdir -p logs && sbatch containers/build.sh  # 首次运行或依赖变更后构建镜像，等作业成功再提交训练
#   sbatch train.sh                  # 集群完整训练（推荐）
#   sbatch train.sh --resume         # 超时/取消后按完成标记续跑旧实验
#   sbatch train.sh --force pretrain # 强制重跑某阶段
# ============================================================
#
#SBATCH --job-name=biai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# GPU jobs on this cluster receive 175G host RAM and 32 CPUs per GPU automatically;
# explicitly passing --mem is rejected by Slurm.
#SBATCH --gres=gpu:h100:1
#SBATCH --partition=h100
#SBATCH --time=24:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/biai-train-%j.out

unset SLURM_EXPORT_ENV

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "[train.sh] 拒绝在登录节点启动重型训练；请使用: sbatch train.sh $*" >&2
    exit 2
fi
cd "${SLURM_SUBMIT_DIR:?submit train.sh from the repository root}"
if [[ ! -f pyproject.toml || ! -f train.sh ]]; then
    echo "[train.sh] 请从 BIAI 仓库根目录提交: sbatch train.sh $*" >&2
    exit 2
fi

# Keep PyTorch's CUDA allocator on fixed segments for reproducible peak-memory
# stress tests and training, as requested. Every pipeline subprocess inherits it.
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
# The slow HF tokenizer otherwise writes one informational truncation warning
# per sequence pair (millions of lines) even though truncation is intentional.
export TRANSFORMERS_VERBOSITY="error"

export BIAI_DATA_ROOT="/hnvme/workspace/b271dd13-biai"
LOG_DIR="$PWD/logs/$SLURM_JOB_ID"
export BIAI_LOG_DIR="$LOG_DIR"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG_FILE="$LOG_DIR/pipeline-$STAMP.log"
RESOURCE_LOG="$LOG_DIR/gpu-vram-${SLURM_JOB_ID}-$STAMP.csv"

# Sample whole-device VRAM and utilization throughout the job.  The monitor is
# tied to this shell so cancellation/failure cannot leave it running.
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

echo "[train.sh] $(date '+%F %T') 一键训练启动，日志: $LOG_FILE"
echo "[train.sh] 资源: 1 GPU / ${SLURM_CPUS_PER_TASK:-32} CPU / 自动分配175G RAM，VRAM监控: $RESOURCE_LOG"
echo "[train.sh] PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
echo "[train.sh] 当前为完整训练 split；总时长将显著高于旧版 5% 抽样配置，请按日志观察"
echo "[train.sh] 中断后重跑本脚本即断点续跑"

# 缓存为作业私有，不需要清理其他作业的锁。
./containers/python.sh -u cluster_pipeline.py "$@" 2>&1 | tee "$LOG_FILE"
