"""Recompute library exclusions, vocabulary-free graph keys and pair eligibility in parallel."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import tempfile

from audit_task2 import ElfCode, graph_key
from cluster_pipeline import extract_inputs, job_storage
from task2_clean import SPLITS
from task2_gap import checked_keys
from task2_gap_inputs import _windows
from task2_gap_libraries import build_key, inspect_staged
from train_task2_combined import digest, stage_split

SOURCE_SHA = "b2be4d0d5be4550e6d13a4ed7e42db433f8fe08a15000abadc6aa3db1c242744"
AUDIT_SHA = "7b12e07eb3e7b6d1e7ee312a01d70f565573d4495a7bf5691562a474f3e7b17f"
EXPECTED_REMOVED = {"train": 10000, "val": 1488, "test": 1152}


def validate_run(workspace, path):
    run = Path(path).resolve(strict=True)
    if run.parent != workspace / "task2-v3/runs" or not run.name.startswith("repaired-"):
        raise ValueError(f"Unexpected v3 run directory: {run}")
    return run


def _start_tokenizer():
    from models.tokenizer import AsmTokenizer
    global _tokens
    tokenizer = AsmTokenizer()
    _tokens = lru_cache(maxsize=24000)(tokenizer._tokenize)


def without_vocab(row, tokenize):
    """Match the 126 content positions, before any train-only UNK mapping."""
    blocks = [tokenize(b)[:126] for b in row["instruction_blocks"]]
    adj = row["adjacency_matrix"]
    if (adj["shape"] != [len(blocks)] * 2 or not all(v == 1 for v in adj["data"])
            or len(adj["row"]) != len(adj["data"])):
        raise ValueError("Unexpected adjacency shape or edge weights")
    return graph_key(blocks, sorted(zip(adj["row"], adj["col"], strict=True)))


def _window(window):
    path, first, offset, n = window
    with path.open("rb") as f:
        f.seek(offset)
        return first, [without_vocab(json.loads(f.readline()), _tokens) for _ in range(n)]


def signatures(outputs, workers):
    _start_tokenizer()
    result = {}
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for part in SPLITS:
            path = outputs / f"baseline-{part}.jsonl"
            seq = []
            for first, sigs in pool.imap(_window, _windows(path)):
                if len(seq) != first:
                    raise ValueError("Unexpected signature order")
                seq.extend(sigs)
            result[part] = seq
            print("[families] raw token signatures", part, len(seq), flush=True)
    return result


def _defined(path):
    elf = ElfCode(path)
    return path.name, {name for addr, names in elf.names.items() for name in names
                       if elf.occurrences[name] == 1 and elf.function(addr) is not None}


def ranking_symbols(scratch, workers):
    """Require a unique, nonempty ELF symbol for each side of an auxiliary pair."""
    paths = [p for p in (scratch / "binaries").glob("*/*") if build_key(p.name)[3] in ("O2", "O3")]
    if len(paths) != 400:
        raise ValueError("Missing GCC O2/O3 files")
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        symbols = dict(pool.imap_unordered(_defined, paths))
    eligible = {}
    for part in SPLITS:
        keys = checked_keys(scratch / "outputs", part)
        eligible[part] = [i for i, key in enumerate(keys) if key[3] in ("O2", "O3")
                          and key[0] in symbols[key[5]]]
    print("[ranking] unique symbols", {k: len(v) for k, v in eligible.items()}, flush=True)
    return eligible


def libraries(workspace, scratch, data, workers):
    matched, _, record = inspect_staged(scratch, workers, data)
    previous = workspace / "task2-v2/diagnostics/libraries-1800141.json.gz"
    if digest(previous) != AUDIT_SHA:
        raise ValueError("Changed library evidence")
    with gzip.open(previous, "rt") as f:
        recorded = json.load(f)
    if (recorded["data"] != data or matched != {tuple(k) for k in recorded["matched_symbols"]}
            or len(matched) != 790 or any(k[:2] != ("arm64", "libclamav.so.9.0.0") for k in matched)):
        raise ValueError("Replayed per-target ELF rule differs from the original audit")
    if any(sum(record["coverage"][s].values()) != n for s, n in EXPECTED_REMOVED.items()):
        raise ValueError("Unexpected exclusion counts")
    print("[libraries] verified", len(matched), "symbols", flush=True)
    return sorted(matched)


def build_index(workspace, scratch, run):
    target = run / "index.json.gz"
    if target.exists():
        raise FileExistsError(target)
    source = stage_split(workspace / "task2-v2/features", scratch)
    if source["split_sha256"] != SOURCE_SHA:
        raise ValueError("Unexpected combined data")
    if extract_inputs(workspace / "data/Dataset-1.zip", scratch / "binaries") != 1000:
        raise ValueError("Incomplete source archive")
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("fork")) as pool:
        library = pool.submit(libraries, workspace, scratch, source, 14)
        features = pool.submit(signatures, scratch / "outputs", 18)
        symbols = pool.submit(ranking_symbols, scratch, 12)
        doc = dict(source=source, audit_sha256=AUDIT_SHA, job=os.environ["SLURM_JOB_ID"],
                   excluded=library.result(), signatures=features.result(), eligible=symbols.result())
    for s in SPLITS:
        if len(doc["signatures"][s]) != sum(source["counts"][s].values()):
            raise ValueError("Incomplete index")
    with tempfile.NamedTemporaryFile(dir=run, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with gzip.open(partial, "wt", compresslevel=2) as f:
            json.dump(doc, f, separators=(",", ":"), sort_keys=True)
        with gzip.open(partial, "rt") as f:
            if json.load(f) != json.loads(json.dumps(doc)):
                raise ValueError("Index readback failure")
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    print("Index", target, digest(target), flush=True)


if __name__ == "__main__":
    import sys
    with job_storage() as (workspace, scratch):
        build_index(workspace, scratch, validate_run(workspace, sys.argv[1]))
