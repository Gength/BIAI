#!/usr/bin/env bash
# ./submit_task2_combined.sh [--from-bert RUN_DIR BERT_JOB_ID]
# Each stage uses one H100. Both platform trainers share the Task 2 allocation.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
workspace=/hnvme/workspace/b271dd13-biai
root="$workspace/task2-v2"
for input in "$workspace/containers/biai.sif" "$root/features/combined/split.tar.gz" "$root/features/validation.json.gz"; do
    [[ -s "$input" ]] || { echo "Missing $input" >&2; exit 1; }
done
mkdir -p logs "$root/runs"
dependency=()
if [[ $# == 0 ]]; then
    run=$(mktemp -d "$root/runs/combined-$(date +%Y%m%d-%H%M%S)-XXXXXX")
    archive="$run/source.tar.gz"
elif [[ $# == 3 && $1 == --from-bert ]]; then
    run=$(realpath -e "$2")
    bert=$3
    [[ $(dirname "$run") == "$root/runs" && ${run##*/} == combined-* && $bert =~ ^[0-9]+$ && -s "$run/pretrain.tar.gz" ]] || {
        echo "Expected a completed combined BERT run and numeric job ID" >&2
        exit 2
    }
    for platform in x64 arm64; do
        [[ ! -e "$run/task2-$platform.tar.gz" ]] || { echo "Existing Task 2 archive for $platform" >&2; exit 2; }
    done
    # Preserve the snapshot used for the completed BERT stage.
    archive=$(mktemp --suffix=.tar.gz "$run/source-task2-XXXXXX")
else
    echo "Usage: $0 [--from-bert RUN_DIR BERT_JOB_ID]" >&2
    exit 2
fi
printf 'Run %s\nSource %s\n' "$run" "$archive"
tar -czf "$archive" .python-version pyproject.toml uv.lock \
    containers/python.sh containers/biai.def models/*.py paths.py pipeline.py \
    cluster_pipeline.py bert4_pretrain.py bert4_task2.py train_task2_combined.py \
    train_task2_combined.sh submit_task2_combined.sh
digest=$(sha256sum "$archive")
digest=${digest%% *}
single_gpu=(--nodes=1 --ntasks=1 --ntasks-per-node=1 --gres=gpu:h100:1)
if [[ $# == 0 ]]; then
    bert=$(sbatch --parsable "${single_gpu[@]}" --job-name=biai-v2-bert \
        train_task2_combined.sh pretrain "$run" "$digest")
    bert=${bert%%;*}
    dependency=(--dependency="afterok:$bert" --kill-on-invalid-dep=yes)
    printf 'BERT %s\n' "$bert"
else
    printf 'Reusing completed BERT %s\n' "$bert"
fi
task2=$(sbatch --parsable "${single_gpu[@]}" --job-name=biai-v2-task2 --time=16:00:00 \
    "${dependency[@]}" train_task2_combined.sh task2 "$run" "$digest" "$bert" "${archive##*/}")
printf 'Task 2 x64 + arm64 on one H100 %s\n' "${task2%%;*}"
