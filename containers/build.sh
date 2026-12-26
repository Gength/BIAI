#!/bin/bash -l
# From the repository root, run mkdir -p logs && sbatch containers/build.sh
#SBATCH --job-name=biai-build
#SBATCH --partition=preempt_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --export=NONE
#SBATCH --output=logs/biai-build-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root with sbatch}"
dest=/hnvme/workspace/b271dd13-biai/containers
mkdir -p "$dest"
staged="$dest/.biai-$SLURM_JOB_ID.sif"
trap 'if [[ -f "$staged" ]]; then unlink "$staged"; fi' EXIT

export APPTAINER_TMPDIR="${TMPDIR:-/tmp}"
export GOMAXPROCS="$SLURM_CPUS_PER_TASK"
apptainer build --disable-cache --fakeroot \
    --build-arg "UV_BIN=$(command -v uv)" \
    --mksquashfs-args "-processors 4 -mem 512M -comp zstd -Xcompression-level 3" \
    "$staged" containers/biai.def

# Test the same nested uv invocation as the pipeline before publishing.
apptainer exec --cleanenv --env OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1 \
    "$staged" uv run python -m unittest discover -s tests -p test_regressions.py
chmod 555 "$staged"
mv -T "$staged" "$dest/biai.sif"
sha256sum "$dest/biai.sif"
