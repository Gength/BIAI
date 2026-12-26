#!/usr/bin/env bash
# Frozen Task 2 diagnostics. All stages run on CPU-only nodes.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p logs
submit_gap_job() {
    local id
    id=$(sbatch --parsable "$@") || return 1
    id=${id%%;*}
    [[ $id =~ ^[0-9]+$ ]] || return 1
    printf '%s' "$id"
}
test_job=$(submit_gap_job --job-name=biai-gap-test task2_gap.sh predict test)
printf 'Same-sample CPU comparison %s\n' "$test_job"
val_job=$(submit_gap_job --job-name=biai-gap-val --time=00:20:00 task2_gap.sh predict val)
printf 'Validation diagnostics %s\n' "$val_job"
inputs=$(submit_gap_job --job-name=biai-gap-inputs --cpus-per-task=48 --time=00:20:00 task2_gap.sh evidence)
printf 'Input and ELF audit %s\n' "$inputs"
overlap=$(submit_gap_job --job-name=biai-gap-overlap --time=00:07:00 --cpus-per-task=48 \
    --dependency="afterok:$inputs" --kill-on-invalid-dep=yes task2_gap.sh overlap "$inputs")
printf 'Cross-split matches %s\n' "$overlap"
operands=$(submit_gap_job --job-name=biai-gap-operands --time=00:07:00 --cpus-per-task=48 \
    --dependency="afterok:$inputs" --kill-on-invalid-dep=yes task2_gap.sh operands "$inputs")
printf 'Operand and debug-record checks %s\n' "$operands"
summary=$(submit_gap_job --job-name=biai-gap-report --time=00:07:00 --cpus-per-task=48 \
    --dependency="afterok:$test_job:$val_job:$inputs" --kill-on-invalid-dep=yes \
    task2_gap.sh report --inputs "$inputs" --test "$test_job" --val "$val_job")
printf 'Summary %s\n' "$summary"
