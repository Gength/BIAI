"""Build the isolated Task 2 v3 split, re-encode every row and write train/val pairs."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile

from cluster_pipeline import job_storage
from task2_clean import ARCHS, SPLITS, _publish, _save, build_train_vocab
from task2_gap import checked_keys, load_pickle
from task2_gap_inputs import _encode, _setup, _windows
from task2_gap_overlap import address_name
from task2_report import ceiling
from task2_v3_index import AUDIT_SHA, EXPECTED_REMOVED, SOURCE_SHA, validate_run
from task2_v3_split import split_rows
from train_task2_combined import digest, stage_split


def excluded(key, project, symbols):
    name, compiler, _, opt, arch, binary = key
    return (project == "clamav" and compiler == "gcc" and opt in ("O0", "O1", "O2", "O3")
            and (arch, binary.partition("_")[2], name) in symbols)


def retained_rows(source, index):
    projects = json.loads((source / "binary-project-map.json").read_text())
    symbols = {tuple(k) for k in index["excluded"]}
    if len(symbols) != 790 or any(s[:2] != ("arm64", "libclamav.so.9.0.0") for s in symbols):
        raise ValueError("Unverified exclusion scope")
    removed, rows, routes = Counter(), [], {}
    discarded = Counter()
    for part in SPLITS:
        keys = checked_keys(source, part)
        eligible = set(index["eligible"][part])
        routes[part] = []
        for i, (key, sig) in enumerate(zip(keys, index["signatures"][part], strict=True)):
            name, _, gcc, opt, arch, binary = key
            project = projects[binary]
            if excluded(key, project, symbols):
                routes[part].append(None)
                removed[part] += 1
                discarded[name] += 1
                continue
            routes[part].append(len(rows))
            rows.append(dict(name=name, project=project, gcc=gcc, arch=arch, opt=opt,
                             binary=binary, target=binary.partition("_")[2], key=key,
                             sig=sig, eligible=i in eligible and not address_name(name)))
    if (removed != EXPECTED_REMOVED or len(discarded) != 790 or set(discarded.values()) != {16}
            or len({r["key"] for r in rows}) != len(rows)):
        raise ValueError("Unexpected removal counts, duplicate keys or incomplete builds")
    if Counter(r["arch"] for r in rows) != {"x64": 213268, "arm64": 187060}:
        raise ValueError("Unexpected retained platform totals")
    return rows, routes


def write_split(source, out, rows, routes, assignments):
    """Route original lines unchanged; only the split, order and indices change."""
    positions = {s: [] for s in SPLITS}
    shutil.copyfile(source / "binary-project-map.json", out / "binary-project-map.json")
    with ExitStack() as stack:
        writers = {s: stack.enter_context((out / f"baseline-{s}.jsonl").open("xb")) for s in SPLITS}
        for old in SPLITS:
            with (source / f"baseline-{old}.jsonl").open("rb") as f:
                for i, line in zip(routes[old], f, strict=True):
                    if i is not None:
                        s = assignments[i]
                        writers[s].write(line)
                        positions[s].append(i)
    for s, ids in positions.items():
        keys = [rows[i]["key"] for i in ids]
        _save(out / f"{s}-function-idx-mapping.pkl", {k: i for i, k in enumerate(keys)})
        for arch in ARCHS:
            _save(out / f"task2-{arch}-{s}-functions.pkl", [k for k in keys if k[4] == arch])
        if checked_keys(out, s) != keys:
            raise ValueError("Index and function list verification failed")
    if sorted(i for ids in positions.values() for i in ids) != list(range(len(rows))):
        raise ValueError("A retained function is missing or repeated")
    return positions


def cross_split_links(rows, assignments):
    """Catch additional collisions induced by the new training vocabulary."""
    owners, links = {}, []
    for i, (r, part) in enumerate(zip(rows, assignments, strict=True)):
        other = owners.setdefault((r["arch"], r["encoded"]), i)
        if part != assignments[other]:
            links.append((other, i))
    return links


def encode_all(out, rows, positions, workers):
    _setup(out)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for part, ids in positions.items():
            n = 0
            windows = _windows(out / f"baseline-{part}.jsonl")
            for batch in pool.imap_unordered(_encode, windows):
                for i, a, opt, _, sig, _, _ in batch:
                    row = rows[ids[i]]
                    if (a, opt) != (row["arch"], row["opt"]):
                        raise ValueError("Model graph label does not match the key")
                    row["encoded"] = sig
                    n += 1
            if n != len(ids):
                raise ValueError(f"{part} ended early")


def make_pairs(rows):
    """Require the same build and exact symbol, but distinct final tensors."""
    by_key = defaultdict(dict)
    for i, r in enumerate(rows):
        if r["opt"] not in ("O2", "O3"):
            continue
        levels = by_key[r["arch"], r["project"], r["target"], r["gcc"], r["name"]]
        if r["opt"] in levels:
            raise ValueError("Duplicate optimization level for one symbol and build")
        levels[r["opt"]] = i
    pairs, counts = [], Counter()
    for levels in by_key.values():
        if len(levels) != 2:
            continue
        i, j = levels["O2"], levels["O3"]
        counts["matched"] += 1
        if not rows[i]["eligible"] or not rows[j]["eligible"]:
            counts["ambiguous_symbol"] += 1
        elif rows[i]["encoded"] == rows[j]["encoded"]:
            counts["identical"] += 1
        else:
            pairs.append([i, j])
    counts["pairs"] = len(pairs)
    return pairs, dict(counts)


def build_pairs(out, rows, positions):
    from models.task2_ranking import load_pairs, PairedBatchSampler

    stats = {}
    for part, ids in positions.items():
        stats[part] = {}
        sizes = defaultdict(list)
        with (out / f"baseline-{part}.jsonl").open("rb") as f:
            for i, line in zip(ids, f, strict=True):
                sizes[rows[i]["arch"]].append(len(json.loads(line)["instruction_blocks"]))
        for arch in ARCHS:
            cohort = [rows[i] for i in ids if rows[i]["arch"] == arch]
            funcs = load_pickle(out / f"task2-{arch}-{part}-functions.pkl")
            if funcs != [r["key"] for r in cohort]:
                raise ValueError(f"Wrong platform list order for {arch}/{part}")
            stat = stats[part][arch] = dict(input_audit=ceiling(cohort, "encoded"))
            if part == "test":
                continue
            pairs, ns = make_pairs(cohort)
            path = out / f"task2-{arch}-{part}-pairs.json"
            path.write_text(json.dumps(pairs, separators=(",", ":")))
            loaded = load_pairs(path, funcs, arch)
            if not loaded or len(loaded) != len(pairs):
                raise ValueError("Missing or unreadable ranking pairs")
            if part == "train":
                shape = sizes[arch]
                sampler = PairedBatchSampler([n + n*n//128 for n in shape], shape,
                                               loaded, 10, 1536, 42)
                ns["over_budget"] = sampler.skipped
                ns["used_for_ranking"] = len(sampler.pairs)
                for epoch in range(15):
                    sampler.set_epoch(epoch)
                    seen = bytearray(len(cohort))
                    n_pairs = 0
                    for j, batch in enumerate(sampler):
                        if len(batch) != min(10, len(cohort) - j*10):
                            raise ValueError("Inconsistent logical batch size")
                        n_pairs += sampler.pair_count(batch)
                        for i in batch:
                            if seen[i]:
                                raise ValueError("Repeated training example")
                            seen[i] = 1
                    if not all(seen) or n_pairs != len(sampler.pairs):
                        raise ValueError("Sampler does not cover every example and ranking pair")
            stat["ranking"] = ns
    return stats


def build(workspace, scratch, run, workers=36):
    dest = run / "data"
    if dest.exists():
        raise FileExistsError(dest)
    source_dir = scratch / "source"
    source = stage_split(workspace / "task2-v2/features", source_dir)
    index_path = run / "index.json.gz"
    with gzip.open(index_path, "rt") as f:
        index = json.load(f)
    if (index["source"] != source or source["split_sha256"] != SOURCE_SHA
            or index["audit_sha256"] != AUDIT_SHA):
        raise ValueError("Index is not from the approved combined split")
    source_dir = source_dir / "outputs"
    rows, routes = retained_rows(source_dir, index)
    print("Verified exclusions", EXPECTED_REMOVED, "retained", len(rows), flush=True)
    links = set()
    attempt = 0
    while True:
        attempt += 1
        assignments, stats = split_rows(rows, seed=42, extra_links=sorted(links))
        print("Split", attempt, json.dumps(stats, sort_keys=True), flush=True)
        with tempfile.TemporaryDirectory(dir=scratch, prefix="repartition-") as local:
            out = Path(local)
            positions = write_split(source_dir, out, rows, routes, assignments)
            vocab_size = build_train_vocab(out, workers=min(workers, 24))
            encode_all(out, rows, positions, workers)
            extra = set(cross_split_links(rows, assignments))
            if extra:
                if not extra.difference(links):
                    raise ValueError("Previously merged inputs crossed split boundaries")
                links.update(extra)
                print("Merging additional collisions after encoding", len(extra), flush=True)
                continue
            quality = build_pairs(out, rows, positions)
            print("Encoded input overlaps across splits: 0", flush=True)
            print("Quality checks", json.dumps(quality, sort_keys=True), flush=True)
            manifest = dict(profile="repaired", job=os.environ["SLURM_JOB_ID"],
                            index_job=index["job"], index_sha256=digest(index_path),
                            source=source, removed=EXPECTED_REMOVED, excluded=index["excluded"],
                            split=stats, checks=quality, encoded_overlap=0, passes=attempt,
                            vocab_size=vocab_size, vocab_sha256=digest(out / "baseline-vocab.txt"),
                            counts={s: v["by_arch"] for s, v in stats["splits"].items()})
            _publish(dest, out, manifest, manifest_name="manifest.json.gz")
            print("Verified and saved", dest, manifest["split_sha256"], flush=True)
            break


if __name__ == "__main__":
    with job_storage() as (workspace, scratch):
        build(workspace, scratch, validate_run(workspace, sys.argv[1]))
