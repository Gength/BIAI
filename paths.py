"""Shared filesystem locations for the cluster run.

The repository directory is kept for source code only. Dataset artifacts,
training outputs, and the Hugging Face cache live below ``BIAI_DATA_ROOT``.
The environment variable is useful when running the same code on another
machine; the cluster workspace is the default required by this project.
"""
import os


DEFAULT_DATA_ROOT = "/hnvme/workspace/b271dd13-biai"
DATA_ROOT = os.path.abspath(
    os.environ.get("BIAI_DATA_ROOT") or DEFAULT_DATA_ROOT
)
BASELINE_DIR = os.path.join(DATA_ROOT, "baseline")
OUTPUT_DIR = os.path.join(DATA_ROOT, "outputs")
RAW_DATASET_DIR = os.path.join(DATA_ROOT, "data", "Dataset-1")

