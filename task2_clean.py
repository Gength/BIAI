"""Derive a Task 2 split without the ClamAV targets' shared library symbols.

Run with sbatch task2_clean.sh. The exclusion rule uses ELF definitions only,
independently of all split assignments, labels, graph identities and scores.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import tarfile
import tempfile

from audit_task2 import ElfCode, SplitUnpickler
from cluster_pipeline import extract_inputs
from task2_linkage import TARGETS


ARCHS = ("x64", "arm64")
SPLITS = ("train", "val", "test")
GCC = ("4.8", "5", "7", "9")
OPTS = ("O0", "O1", "O2", "O3")
RULE = "clamav-defined-symbol-intersection-v1"


def _defined_names(path):
    elf = ElfCode(path)
    expected = "EM_X86_64" if path.name.startswith("x64-") else "EM_AARCH64"
    if elf.machine != expected or not elf.occurrences:
        raise ValueError(f"Unexpected architecture or missing function symbols: {path.name}")
    return set(elf.occurrences)


def build_exclusions(dataset_dir, workers=12):
    """Intersect all 48 specified builds independently on each platform."""
    root = Path(dataset_dir) / "clamav"
    result = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for arch in ARCHS:
            paths = [root / f"{arch}-gcc-{version}-{opt}_{target}"
                     for target in TARGETS for version in GCC for opt in OPTS]
            if not all(p.is_file() for p in paths):
                raise ValueError(f"Incomplete ClamAV build matrix for {arch}")
            result[arch] = frozenset(set.intersection(*pool.map(_defined_names, paths)))
    return result


def load_exclusions(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        doc = json.load(f)
    if doc["rule"] != RULE or set(doc["targets"]) != set(TARGETS):
        raise ValueError("Incompatible Task 2 exclusion manifest")
    return {arch: frozenset(doc["symbols"][arch]) for arch in ARCHS}


def is_excluded(key, exclusions):
    """Match the exact six-tuple key, scoped to the audited targets and platform."""
    name, compiler, _, opt, arch, filename = key
    return (compiler == "gcc" and opt in OPTS and filename.partition("_")[2] in TARGETS
            and name in exclusions[arch])


def _training_tokens(task):
    from models.tokenizer import AsmTokenizer

    path, start, end = task
    tokenizer = AsmTokenizer()
    with path.open("rb") as f:
        if start:
            f.seek(start - 1)
            f.readline()  # Move to the first line whose start is >= start.
        while f.tell() < end:
            tokenizer.build_vocab(json.loads(f.readline())["instruction_blocks"])
    return list(tokenizer.vocab)


def build_train_vocab(output_dir, workers=12):
    """Merge contiguous ranges in file order, preserving first-occurrence IDs."""
    from models.tokenizer import AsmTokenizer
    from split_dataset import _extend_vocab_tokens

    output_dir = Path(output_dir)
    path = output_dir / "baseline-train.jsonl"
    size = path.stat().st_size
    if not size:
        raise ValueError("No retained training rows")
    stride = max(1 << 20, (size + workers - 1) // workers)
    tasks = [(path, start, min(start + stride, size)) for start in range(0, size, stride)]
    tokenizer = AsmTokenizer()
    if len(tasks) == 1:
        _extend_vocab_tokens(tokenizer, _training_tokens(tasks[0]))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for tokens in pool.map(_training_tokens, tasks):
                _extend_vocab_tokens(tokenizer, tokens)
    tokenizer.save_vocab(str(output_dir / "baseline-vocab.txt"))
    return len(tokenizer.vocab)


def _load(path):
    with path.open("rb") as f:
        return SplitUnpickler(f).load()


def _save(path, value):
    with path.open("xb") as f:
        pickle.dump(value, f)


def filter_split(source_dir, output_dir, exclusions, workers=12):
    """Filter original rows in order and rebuild all references in a fresh outputs/."""
    source, output = Path(source_dir), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Expected an empty output directory: {output}")
    project_map = "binary-project-map.json"
    projects = json.loads((source / project_map).read_text())
    shutil.copyfile(source / project_map, output / project_map)
    assignments = {}
    counts = {}
    for split in SPLITS:
        mapping = f"{split}-function-idx-mapping.pkl"
        index = _load(source / mapping)
        keys = [None] * len(index)
        for key, i in index.items():
            if not (0 <= i < len(keys)) or keys[i] is not None:
                raise ValueError(f"Invalid source line index in {split}: {i}")
            keys[i] = key
        retained = {}
        removed = {arch: Counter() for arch in ARCHS}
        jsonl = f"baseline-{split}.jsonl"
        with (source / jsonl).open("rb") as src, (output / jsonl).open("xb") as dst:
            for key, line in zip(keys, src, strict=True):
                name, _, _, opt, arch, filename = key
                project = projects[filename]
                if assignments.setdefault((project, name), split) != split:
                    raise ValueError(f"Source group spans splits: {project}/{name}")
                row = json.loads(line)
                if (row["opt"], row["arch"]) != (opt, arch):
                    raise ValueError(f"Key and JSONL labels disagree in {split}")
                if is_excluded(key, exclusions):
                    if project != "clamav":
                        raise ValueError(f"Unexpected project for ClamAV target: {filename}")
                    removed[arch][filename.partition("_")[2]] += 1
                else:
                    retained[key] = len(retained)
                    dst.write(line)
        _save(output / mapping, retained)
        counts[split] = {}
        for arch in ARCHS:
            filename = f"task2-{arch}-{split}-functions.pkl"
            functions = _load(source / filename)
            if (len(set(functions)) != len(functions)
                    or set(functions) != {k for k in index if k[4] == arch}):
                raise ValueError(f"Task 2 list disagrees with source mapping: {filename}")
            kept = [k for k in functions if k in retained]
            _save(output / filename, kept)
            counts[split][arch] = dict(input=len(functions), kept=len(kept),
                                       removed=len(functions) - len(kept),
                                       removed_by_target=dict(removed[arch]),
                                       kept_by_opt=dict(Counter(k[3] for k in kept)))
        print(split, json.dumps(counts[split], sort_keys=True), flush=True)
    build_train_vocab(output, workers)
    return counts


def _stage_archive(path, output):
    output.mkdir()
    wanted = {"binary-project-map.json"}
    for split in SPLITS:
        wanted.update((f"baseline-{split}.jsonl", f"{split}-function-idx-mapping.pkl"))
        wanted.update(f"task2-{arch}-{split}-functions.pkl" for arch in ARCHS)
    with tarfile.open(path, "r|gz") as src:
        for member in src:
            name = Path(member.name).name
            if member.isfile() and member.name == "outputs/" + name and name in wanted:
                with (output / name).open("xb") as dst:
                    shutil.copyfileobj(src.extractfile(member), dst, 1 << 20)
                wanted.remove(name)
    if wanted:
        raise ValueError(f"Missing files in {path}: {sorted(wanted)}")


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _publish(dest, output, manifest, *, manifest_name="exclusions.json.gz"):
    """Atomically publish a verified archive and its manifest without replacing earlier runs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".clean-") as tmp:
        stage = Path(tmp)
        archive = stage / "split.tar.gz"
        expected = {}
        with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
            for path in sorted(output.iterdir()):
                name = "outputs/" + path.name
                expected[name] = _digest(path)
                tar.add(path, arcname=name)
        with tarfile.open(archive, "r|gz") as tar:
            actual = {m.name: hashlib.file_digest(tar.extractfile(m), "sha256").hexdigest()
                      for m in tar if m.isfile()}
        if expected != actual:
            raise ValueError("Archive verification failed")
        manifest["split_sha256"] = _digest(archive)
        meta = stage / manifest_name
        with gzip.open(meta, "wt", encoding="utf-8") as f:
            json.dump(manifest, f, sort_keys=True)
        with gzip.open(meta, "rt") as f:
            if json.load(f) != manifest:
                raise ValueError("Manifest verification failed")
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Use sbatch task2_clean.sh")
    workspace = Path(os.environ["BIAI_DATA_ROOT"]).resolve(strict=True)
    tmp = Path(os.environ["TMPDIR"]).resolve(strict=True)
    if (not any(tmp.is_relative_to(p) for p in ("/tmp", "/scratch", "/scratchssd"))
            or tmp.stat().st_dev == workspace.stat().st_dev):
        raise SystemExit("Expected Slurm node-local TMPDIR")
    dest = workspace / "task2-v2" / "clean"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=tmp, prefix="task2-clean-") as local:
        scratch = Path(local)
        os.environ.update(BIAI_DATA_ROOT=local, HF_HOME=local, XDG_CACHE_HOME=local)
        dataset = workspace / "data/Dataset-1.zip"
        extract_inputs(dataset, scratch / "dataset")
        exclusions = build_exclusions(scratch / "dataset", args.workers)
        print("Shared symbols", {a: len(s) for a, s in exclusions.items()})
        source = workspace / "archives/split.tar.gz"
        _stage_archive(source, scratch / "source")
        output = scratch / "outputs"
        counts = filter_split(scratch / "source", output, exclusions, args.workers)
        manifest = dict(rule=RULE, targets=list(TARGETS), gcc=list(GCC), opts=list(OPTS),
                        symbols={a: sorted(s) for a, s in exclusions.items()},
                        counts=counts, vocab_size=len((output / "baseline-vocab.txt").read_text().splitlines()),
                        dataset_sha256=dataset.with_suffix(".zip.sha256").read_text().split()[0],
                        source_split_sha256=_digest(source))
        _publish(dest, output, manifest)
        print(f"Verified {dest}, vocab={manifest['vocab_size']} sha256={manifest['split_sha256']}")


if __name__ == "__main__":
    main()
