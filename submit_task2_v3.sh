#!/usr/bin/env bash
# Fresh run: ./submit_task2_v3.sh
# Continue after the independent CPU indexing stage: ./submit_task2_v3.sh --indexed RUN_DIR
set -euo pipefail
umask 077
cd "$(dirname "$0")"
base=/hnvme/workspace/b271dd13-biai
runs="$base/task2-v3/runs"
mkdir -p logs "$runs"
for input in containers/biai.sif data/Dataset-1.zip task2-v2/features/combined/split.tar.gz \
             task2-v2/features/validation.json.gz task2-v2/diagnostics/libraries-1800141.json.gz; do
    [[ -s "$base/$input" ]] || { echo "Missing $base/$input" >&2; exit 1; }
done
if [[ $# == 0 ]]; then
    run=$(mktemp -d "$runs/repaired-$(date +%Y%m%d-%H%M%S)-XXXXXX")
    phase=all
elif [[ $# == 2 && $1 == --indexed ]]; then
    run=$(realpath -e "$2")
    [[ $(dirname "$run") == "$runs" && ${run##*/} == repaired-* && -s "$run/index.json.gz" ]] || exit 2
    phase=build
else
    echo "Usage: $0 [--indexed RUN_DIR]" >&2
    exit 2
fi
printf 'Run %s\n' "$run"
[[ ! -e "$run/data" && ! -e "$run/pretrain.tar.gz" ]] || { echo "Run already has data or weights" >&2; exit 2; }
# Use an immutable snapshot for both Slurm allocations, including the CPU checks.
snapshot=$(mktemp --suffix=.tar.gz "$run/source-XXXXXX")
tar -czf "$snapshot" .python-version pyproject.toml uv.lock containers/python.sh containers/biai.def \
    *.py models/*.py tests/test_*.py task2_v3_prepare.sh train_task2_combined.sh submit_task2_v3.sh
digest=$(sha256sum "$snapshot")
digest=${digest%% *}
printf 'Source %s %s\n' "$snapshot" "$digest"
prep=$(sbatch --parsable task2_v3_prepare.sh "$phase" "$run" "$digest" "${snapshot##*/}")
prep=${prep%%;*}
[[ $prep =~ ^[0-9]+$ ]]
printf 'CPU dataset and verification %s\n' "$prep"
# Exactly one GPU allocation. Task 2 starts only after successful BERT publication.
gpu=$(sbatch --parsable --dependency="afterok:$prep" --kill-on-invalid-dep=yes \
    --job-name=biai-v3-train --nodes=1 --ntasks=1 --ntasks-per-node=1 --gres=gpu:h100:1 \
    --partition=h100 --time=22:00:00 --output=logs/biai-v3-train-%j.out \
    train_task2_combined.sh both "$run" "$digest" auto "${snapshot##*/}")
printf 'One H100, BERT then concurrent x64 and arm64 Task 2 %s\n' "${gpu%%;*}"
