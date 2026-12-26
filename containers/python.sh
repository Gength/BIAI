#!/usr/bin/env bash
# Run Python from the built image, e.g. ./containers/python.sh pipeline.py --help
set -euo pipefail
workspace=/hnvme/workspace/b271dd13-biai
root="${BIAI_DATA_ROOT:-$workspace}"
image="$workspace/containers/biai.sif"
if [[ ! -r "$image" ]]; then
    echo "Missing $image. Run sbatch containers/build.sh from the repository root." >&2
    exit 1
fi

# Preserve Slurm's GPU selection even with a clean Python environment.
export APPTAINERENV_BIAI_DATA_ROOT="$root"
export APPTAINERENV_HF_HOME="$root/outputs/cache/huggingface"
for name in SLURM_JOB_ID TMPDIR CUDA_VISIBLE_DEVICES BIAI_LOG_DIR PYTORCH_CUDA_ALLOC_CONF \
            TRANSFORMERS_VERBOSITY OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS; do
    if [[ -v "$name" ]]; then
        export "APPTAINERENV_$name=${!name}"
    fi
done
exec apptainer run --cleanenv --nv --bind "$root" "$image" "$@"
