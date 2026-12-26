"""Slurm entry point. Keep expanded data and caches on the compute node."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import stat
import tarfile
import tempfile
import zipfile


def extract_inputs(source, destination):
    """Read only the gcc x64/arm64 inputs used by normalize_instr.py."""
    expected = source.with_suffix(".zip.sha256").read_text().split()[0]
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {source}")

    count = 0
    with zipfile.ZipFile(source) as archive:
        for entry in archive.infolist():
            parts = entry.filename.split("/")
            if len(parts) != 3 or parts[0] != "Dataset-1":
                continue
            _, project, name = parts
            if project == "z3" or not name.startswith(("x64-gcc-", "arm64-gcc-")):
                continue
            if (project in ("", ".", "..") or "\\" in entry.filename
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError(f"Unsafe dataset member: {entry.filename}")
            path = destination / project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as src, path.open("xb") as dst:
                header = src.read(4)
                if header != b"\x7fELF":
                    raise ValueError(f"Expected ELF: {entry.filename}")
                dst.write(header)
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            count += 1
    return count


def _regular_member(member, destination):
    # Restore only files and directories produced by our own stage archives.
    if not (member.isfile() or member.isdir()):
        raise ValueError(f"Unexpected archive member: {member.name}")
    return tarfile.data_filter(member, destination)


def save_archive(target, scratch, paths):
    """Atomically publish only the listed files or directories from a job."""
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with tarfile.open(partial, "w:gz", compresslevel=1) as archive:
            for path in sorted(paths):
                archive.add(path, arcname=path.relative_to(scratch))
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)


class StageArchives:
    """Save each large dataset once. Keep checkpoints and metrics together."""

    def __init__(self, workspace, scratch):
        self.source = workspace / "data" / "Dataset-1.zip"
        self.archives = workspace / "archives"
        self.scratch = scratch

    def restore(self):
        for group in ("baseline", "split", "training"):
            path = self.archives / f"{group}.tar.gz"
            if path.exists():
                print(f"[storage] restoring {path}", flush=True)
                with tarfile.open(path, "r:gz") as archive:
                    archive.extractall(self.scratch, filter=_regular_member)

    def prepare_inputs(self):
        raw = self.scratch / "data" / "Dataset-1"
        if not raw.exists():
            count = extract_inputs(self.source, raw)
            if count != 1000:
                raise ValueError(f"Expected 1000 selected ELF files, found {count}")
            print(f"[storage] staged {count} ELF files in {raw}", flush=True)

    def save(self, stage):
        outputs = self.scratch / "outputs"
        if stage == "normalize":
            group = "baseline"
            paths = [self.scratch / "baseline"]
        elif stage == "split":
            group = "split"
            paths = [p for p in outputs.iterdir() if p.is_file()]
        else:
            group = "training"
            paths = [p for p in outputs.iterdir()
                     if p.name.startswith("bert4-") or p.name == "results"]

        self.archives.mkdir(exist_ok=True)
        target = self.archives / f"{group}.tar.gz"
        save_archive(target, self.scratch, paths)
        print(f"[storage] saved {stage} to {target}", flush=True)


@contextmanager
def job_storage():
    """Set up node-local data and caches before importing paths or pipeline."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Submit with sbatch train.sh to use compute-node storage")
    workspace = Path(os.environ["BIAI_DATA_ROOT"]).resolve(strict=True)
    tmp = Path(os.environ["TMPDIR"]).resolve(strict=True)
    if (not any(tmp.is_relative_to(base) for base in ("/tmp", "/scratch", "/scratchssd"))
            or tmp.stat().st_dev == workspace.stat().st_dev):
        raise SystemExit(f"Expected node-local Slurm TMPDIR, got {tmp}")

    with tempfile.TemporaryDirectory(prefix="biai-", dir=tmp) as directory:
        scratch = Path(directory)
        os.environ["BIAI_DATA_ROOT"] = directory
        os.environ["HF_HOME"] = str(scratch / "outputs/cache/huggingface")
        os.environ["XDG_CACHE_HOME"] = str(scratch / "cache")
        yield workspace, scratch


def main():
    with job_storage() as (workspace, scratch):
        # paths.py and the training scripts resolve paths at import time.
        from pipeline import main as run_pipeline
        run_pipeline(archives=StageArchives(workspace, scratch))


if __name__ == "__main__":
    main()
