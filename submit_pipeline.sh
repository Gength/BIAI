#!/usr/bin/env bash
# Submit from the login node with ./submit_pipeline.sh. Only one job at a
# time writes the shared archives, even when the run spans multiple days.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

prep=$(sbatch --parsable preprocess.sh)
printf 'Preprocessing %s\n' "$prep"

submit_training_stage() {
    local dependency="$1" job_name="$2" limit="$3"
    shift 3
    sbatch --parsable --dependency="afterok:${dependency%%;*}" \
        --kill-on-invalid-dep=yes --job-name="$job_name" --time="$limit" train.sh "$@"
}

pretrain=$(submit_training_stage "$prep" biai-pretrain 18:00:00 --until pretrain)
printf 'BERT %s\n' "$pretrain"
task1=$(submit_training_stage "$pretrain" biai-task1 22:00:00 --until eval-o3)
printf 'Task 1 %s\n' "$task1"
task2=$(submit_training_stage "$task1" biai-task2 22:00:00)
printf 'Task 2 and summary %s\n' "$task2"
