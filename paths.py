"""Shared filesystem locations for the cluster run.

The repository directory is kept for source code only. Dataset artifacts,
training outputs, and the Hugging Face cache live below ``BIAI_DATA_ROOT``.
On Slurm, cluster_pipeline.py sets this to a private node-local directory
before importing the pipeline. Only compressed artifacts persist in the
workspace. The default remains available to standalone tools.
"""
import os


DEFAULT_DATA_ROOT = "/hnvme/workspace/b271dd13-biai"
DATA_ROOT = os.path.abspath(
    os.environ.get("BIAI_DATA_ROOT") or DEFAULT_DATA_ROOT
)
BASELINE_DIR = os.path.join(DATA_ROOT, "baseline")
OUTPUT_DIR = os.path.join(DATA_ROOT, "outputs")
RAW_DATASET_DIR = os.path.join(DATA_ROOT, "data", "Dataset-1")

