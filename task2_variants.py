"""Build Task 2 addressing and numeric controls using the same archived CFGs.

Run with sbatch task2_variants.sh. All uncompressed intermediate files, including
per-binary blocks, live in a job-local temporary directory.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gzip
import json
import logging
import os
from pathlib import Path
import pickle
import shutil
import tarfile
import tempfile

from audit_task2 import SplitUnpickler
from cluster_pipeline import extract_inputs
from task2_clean import (SPLITS, TARGETS, _digest, _stage_archive, build_exclusions,
                         build_train_vocab, filter_split, load_exclusions)
from task2_immediates import render_variants

VARIANTS = ("address", "numbers", "combined")


def decode_block(arch, address, original, memory, decoder, cache):
    """Stop at the saved instruction count and require an exact legacy replay."""
    from normalize_instr import normalize_instruction_assembly_code

    if not original:
        return ("", "", "")
    n = len(original)
    raw = memory.load(address, (4 if arch == "arm64" else 15) * n)
    variants = [[], [], []]
    for insn, saved in zip(decoder.disasm(raw, address, count=n), original, strict=True):
        # The emitted tokens never use the load address. Verify the legacy
        # string on cache hits, too, so no misaligned block can slip through.
        k = bytes(insn.bytes)
        hit = cache.get(k)
        if hit is None:
            try:
                legacy = normalize_instruction_assembly_code(insn, 64)
            except AttributeError as exc:
                if arch != "arm64" or "scale" not in str(exc):
                    raise
                legacy = "invalid"
            hit = (legacy, render_variants(insn, arch, legacy))
            if len(cache) >= 65536:
                cache.clear()
            cache[k] = hit
        if saved != hit[0]:
            raise ValueError(f"Original tokens disagree at {insn.address:#x}: {saved!r} vs {hit[0]!r}")
        for output, text in zip(variants, hit[1]):
            output.append(text)
    return tuple(" ".join(v) for v in variants)


def convert_binary(task):
    import angr

    path, source, shards, excluded = task
    arch = path.name.split("-", 1)[0]
    # Only the baseline generated locally by our own normalize job is opened.
    with (source / f"output_{path.name}.pkl").open("rb") as f:
        baseline = pickle.load(f)
    proj = angr.Project(str(path), auto_load_libs=False)
    decoder = proj.arch.capstone
    cache, rows, counts = {}, {}, Counter()
    for name, cfg in baseline.items():
        if name in excluded:
            continue
        blocks = [[], [], [], []]
        for addr in sorted(cfg["addr_to_idx"], key=cfg["addr_to_idx"].get):
            original = cfg[addr]
            try:
                texts = decode_block(arch, addr, original, proj.loader.memory, decoder, cache)
            except Exception as exc:
                raise RuntimeError(f"Replay failed for {path.name} {name} {addr:#x}") from exc
            blocks[0].append(" ".join(original))
            for i, text in enumerate(texts, 1):
                blocks[i].append(text)
            counts["blocks"] += 1
            counts["instructions"] += len(original)
            counts["legacy_invalid"] += original.count("invalid")
            counts["combined_invalid"] += texts[2].split().count("invalid")
        rows[name] = blocks
    counts["functions"] = len(rows)
    with (shards / path.name).open("xb") as dst:
        pickle.dump(rows, dst, protocol=pickle.HIGHEST_PROTOCOL)
    return arch, counts


def merge_split(task):
    """Preserve all original keys, order, labels and edges of the clean set."""
    split, clean, scratch, shards = task
    with (clean / f"{split}-function-idx-mapping.pkl").open("rb") as f:
        index = SplitUnpickler(f).load()
    keys = sorted(index, key=index.get)
    filename = f"baseline-{split}.jsonl"
    counts = Counter()
    current = None
    with ExitStack() as stack:
        src = stack.enter_context((clean / filename).open("r"))
        dest = [stack.enter_context((scratch / profile / filename).open("x"))
                for profile in VARIANTS]
        for i, (key, line) in enumerate(zip(keys, src, strict=True)):
            name, _, _, opt, arch, binary = key
            if current != binary:
                with (shards / binary).open("rb") as f:
                    records = SplitUnpickler(f).load()
                current = binary
            row = json.loads(line)
            original, *versions = records[name]
            if (index[key] != i or (row["opt"], row["arch"]) != (opt, arch)
                    or original != row["instruction_blocks"]):
                raise ValueError(f"Misaligned source row {split} {i}")
            for profile, out, blocks in zip(VARIANTS, dest, versions, strict=True):
                if len(blocks) != len(original):
                    raise ValueError(f"Changed node count in {profile}")
                counts[profile + "_changed"] += blocks != original
                row["instruction_blocks"] = blocks
                out.write(json.dumps(row) + "\n")
            counts[arch] += 1
    return split, dict(counts)


def finish_variant(task):
    from task2_variant_eval import evaluate_variant

    profile, folder, staging = task
    count = build_train_vocab(folder, workers=12)
    result = {"vocab": count, "validation": evaluate_variant(folder)}
    if profile != "clean":
        target = staging / profile
        target.mkdir()
        archive = target / "split.tar.gz"
        files = sorted(folder.iterdir())
        expected = {"outputs/" + p.name: _digest(p) for p in files}
        with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
            for path in files:
                tar.add(path, arcname="outputs/" + path.name)
        with tarfile.open(archive, "r|gz") as tar:
            import hashlib
            actual = {m.name: hashlib.file_digest(tar.extractfile(m), "sha256").hexdigest()
                      for m in tar if m.isfile()}
        if expected != actual:
            raise ValueError(f"{profile} archive verification failed")
        result["sha256"] = _digest(archive)
    print(profile, json.dumps(result, sort_keys=True), flush=True)
    return profile, result


def build(workspace, scratch, staging):
    import angr
    import capstone

    dest = workspace / "task2-v2"
    source = workspace / "archives"
    raw = scratch / "data"
    shards = scratch / "shards"
    shards.mkdir()
    if extract_inputs(workspace / "data/Dataset-1.zip", raw) != 1000:
        raise ValueError("Unexpected original dataset")
    clean = scratch / "clean"
    manifest = dest / "clean/exclusions.json.gz"
    exclusions = load_exclusions(manifest) if manifest.is_file() else build_exclusions(raw)
    print("Selected shared symbols", {a: len(s) for a, s in exclusions.items()})
    with tarfile.open(source / "baseline.tar.gz", "r|gz") as archive:
        for member in archive:
            if (member.isfile() and member.name.startswith("baseline/output_")
                    and member.name.endswith(".pkl") and "-Os_" not in member.name):
                archive.extract(member, scratch, filter="data")
    files = sorted((p for p in raw.glob("*/*") if "-Os_" not in p.name),
                   key=lambda p: -p.stat().st_size)
    if len(files) != 800:
        raise ValueError("Unexpected build matrix")
    tasks = [(p, scratch / "baseline", shards,
              exclusions[p.name.split("-", 1)[0]] if p.name.partition("_")[2] in TARGETS else ())
             for p in files]
    counts = {"x64": Counter(), "arm64": Counter()}
    print("Replaying binary instructions with", angr.__version__, capstone.__version__)
    with ProcessPoolExecutor(max_workers=40) as pool:
        for i, (arch, n) in enumerate(pool.map(convert_binary, tasks), 1):
            counts[arch].update(n)
            if i % 50 == 0:
                print(f"Replayed {i}/{len(tasks)}", flush=True)
    print("Replay summary", json.dumps(counts))
    if any(n["combined_invalid"] for n in counts.values()):
        raise ValueError("Unexpected invalid instructions in combined data")
    # The label-only job can run at the same time. Fall back to the same
    # ELF-derived rule if running the feature job independently.
    if manifest.is_file():
        with gzip.open(manifest, "rt") as f:
            metadata = json.load(f)
        clean_path = manifest.parent / "split.tar.gz"
        if (_digest(clean_path) != metadata["split_sha256"]
                or _digest(source / "split.tar.gz") != metadata["source_split_sha256"]
                or load_exclusions(manifest) != exclusions):
            raise ValueError("Incompatible clean archive")
        _stage_archive(clean_path, clean)
    else:
        _stage_archive(source / "split.tar.gz", scratch / "source")
        filter_split(scratch / "source", clean, exclusions)
    for profile in VARIANTS:
        folder = scratch / profile
        folder.mkdir()
        for p in clean.iterdir():
            if p.suffix in (".pkl", ".json"):
                shutil.copyfile(p, folder / p.name)
    with ProcessPoolExecutor(max_workers=3) as pool:
        splits = dict(pool.map(merge_split, [(s, clean, scratch, shards) for s in SPLITS]))
    print("Split counts", json.dumps(splits), flush=True)
    for a in counts:
        if sum(s[a] for s in splits.values()) != counts[a]["functions"]:
            raise ValueError(f"Function coverage mismatch for {a}")
    with ProcessPoolExecutor(max_workers=4) as pool:
        profiles = dict(pool.map(finish_variant, [(v, scratch / v, staging)
                                                  for v in ("clean", *VARIANTS)]))
    report = dict(replay=counts, splits=splits, profiles=profiles,
                  baseline_sha256=_digest(source / "baseline.tar.gz"),
                  source_split_sha256=_digest(source / "split.tar.gz"))
    with gzip.open(staging / "validation.json.gz", "wt") as f:
        json.dump(report, f, sort_keys=True)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Use sbatch task2_variants.sh")
    workspace = Path(os.environ["BIAI_DATA_ROOT"]).resolve(strict=True)
    tmp = Path(os.environ["TMPDIR"]).resolve(strict=True)
    if (not any(tmp.is_relative_to(p) for p in ("/tmp", "/scratch", "/scratchssd"))
            or tmp.stat().st_dev == workspace.stat().st_dev):
        raise SystemExit("Expected Slurm node-local TMPDIR")
    dest = workspace / "task2-v2/features"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with (tempfile.TemporaryDirectory(dir=tmp, prefix="task2-variants-") as local,
          tempfile.TemporaryDirectory(dir=dest.parent, prefix=".features-") as staging):
        os.environ.update(BIAI_DATA_ROOT=local, HF_HOME=local, XDG_CACHE_HOME=local)
        logging.disable(logging.CRITICAL)
        build(workspace, Path(local), Path(staging))
        Path(staging).rename(dest)
        print("Verified variants", dest)


if __name__ == "__main__":
    main()
