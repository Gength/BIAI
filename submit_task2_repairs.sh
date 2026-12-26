#!/usr/bin/env bash
# From the login node, submit independent Task 2 diagnostics and data builds.
# The two token changes share an ELF pass and get independent vocabularies.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
root=/hnvme/workspace/b271dd13-biai/task2-v2

if [[ -s "$root/clean/split.tar.gz" && -s "$root/clean/exclusions.json.gz" ]]; then
    echo "Keeping existing clean split"
else
    sbatch --parsable task2_clean.sh
fi

if [[ -s "$root/features/validation.json.gz" &&
      -s "$root/features/address/split.tar.gz" &&
      -s "$root/features/numbers/split.tar.gz" &&
      -s "$root/features/combined/split.tar.gz" ]]; then
    echo "Keeping existing addressing, numeric and combined splits"
else
    sbatch --parsable task2_variants.sh
fi

if compgen -G "$root/confusion/validation-*.json.gz" >/dev/null; then
    echo "Keeping existing validation confusion report"
else
    sbatch --parsable task2_confusion.sh
fi
