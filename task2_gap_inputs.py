"""Model-independent Task 2 input audit, executed on node-local storage."""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import multiprocessing
import re
from types import SimpleNamespace

from audit_task2 import json_graph_key
from cluster_pipeline import extract_inputs
from task2_confusion import ARCHES, input_signature
from task2_gap import checked_keys, publish
from task2_linkage import inspect_target
from task2_report import ceiling, groups
from train_task2_combined import stage_split


def pct(x, total):
    return round(100 * x / total, 4) if total else None


def pairs23(rows):
    for group in groups(rows, "project", "target", "gcc", "name").values():
        levels = {r["opt"]: r for r in group}
        if len(levels) != len(group):
            raise ValueError("Duplicate level for the same build and symbol")
        if "O2" in levels and "O3" in levels:
            yield levels["O2"], levels["O3"]


def input_stats(rows):
    result = {k: ceiling(rows, k) for k in ("sig", "norm", "text", "cfg")}
    result["within_build"] = ceiling(rows, "project", "target", "name", "gcc", "sig")
    subset = [r for r in rows if r["opt"] in ("O2", "O3")]
    result["o23"] = ceiling(subset, "sig")
    pair_list = list(pairs23(subset))
    result["pair_n"] = len(pair_list)
    for k in ("sig", "norm", "text", "cfg"):
        result["pair_same_" + k] = sum(a[k] == b[k] for a, b in pair_list)
    return result


def _setup(outputs):
    import torch
    from models.tokenizer import AsmTokenizer
    global _DS
    torch.set_num_threads(1)
    tok = AsmTokenizer(vocab_file=str(outputs / "baseline-vocab.txt"))
    tok._tokenize = lru_cache(maxsize=24000)(tok._tokenize)
    _DS = SimpleNamespace(tokenizer=tok, seq_len=128)


def _windows(path, batch=768):
    with path.open("rb") as f:
        start, first, n = 0, 0, 0
        while f.readline():
            n += 1
            if n == batch:
                yield path, first, start, n
                start, first, n = f.tell(), first + n, 0
        if n:
            yield path, first, start, n


def _encode(window):
    from models.graph_dataset import _process_graph

    path, first, offset, n = window
    cache, results = {}, []
    with path.open("rb") as f:
        f.seek(offset)
        for i in range(first, first + n):
            row = json.loads(f.readline())
            norm = json_graph_key(row)
            if norm not in cache:
                ids, adj = _process_graph(_DS, row)
                sig = input_signature(ids, adj)
                text = sha256(ids.numpy().tobytes()).hexdigest()
                cfg = sha256(str(adj.shape).encode() + adj.indices().numpy().tobytes()
                             + adj.values().numpy().tobytes()).hexdigest()
                cache[norm] = (sig, text, cfg)
            results.append((i, row["arch"], row["opt"], norm, *cache[norm]))
    return results


def encode_splits(outputs, data, workers):
    projects = json.loads((outputs / "binary-project-map.json").read_text())
    summaries, retained, assignments = {}, {}, {}
    train_inputs = defaultdict(Counter)
    _setup(outputs)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for split in ("train", "val", "test"):
            keys = checked_keys(outputs, split)
            index = [None] * len(keys)
            windows = _windows(outputs / f"baseline-{split}.jsonl")
            for batch in pool.imap_unordered(_encode, windows):
                for i, arch, opt, norm, sig, text, cfg in batch:
                    name, _, gcc, key_opt, key_arch, binary = keys[i]
                    project = projects[binary]
                    if index[i] or (key_opt, key_arch) != (opt, arch):
                        raise ValueError("Label or position mismatch")
                    if assignments.setdefault((project, name), split) != split:
                        raise ValueError("Source group crossed train/validation/test")
                    row = dict(name=name, binary=binary, project=project, gcc=gcc, arch=arch, opt=opt,
                               target=binary.partition("_")[2], norm=norm, sig=sig, text=text, cfg=cfg)
                    if split == "train":
                        train_inputs[arch, sig][opt] += 1
                    else:
                        row["train_counts"] = dict(train_inputs.get((arch, sig), {}))
                    index[i] = row
            if None in index or Counter(x["arch"] for x in index) != data["counts"][split]:
                raise ValueError(f"Incomplete split {split}")
            summaries[split] = {}
            for arch in ARCHES:
                rows = [r for r in index if r["arch"] == arch]
                stats = input_stats(rows)
                if split != "train":
                    seen = [r for r in rows if r["train_counts"]]
                    stats.update(train_matches=len(seen),
                                 train_same_label=sum(r["opt"] in r["train_counts"] for r in seen))
                summaries[split][arch] = stats
                print(split, arch, json.dumps(stats), flush=True)
            if split != "train":
                retained[split] = index
            del rows, index
    print("Disjoint project/function groups", Counter(assignments.values()), flush=True)
    return summaries, retained


def _elf(task):
    """Independently recover full symbols, plus any recorded compiler options."""
    from elftools.elf.elffile import ELFFile
    path, _ = task
    name, (_, _, views) = inspect_target(task)
    cu_flags = Counter()
    with path.open("rb") as f:
        elf = ELFFile(f)
        section = elf.get_section_by_name(".GCC.command.line")
        if elf.has_dwarf_info(strict=True):
            for unit in elf.get_dwarf_info().iter_CUs():
                attr = unit.get_top_DIE().attributes.get("DW_AT_producer")
                value = attr.value.decode(errors="replace") if attr else ""
                flags = re.findall(r"(?:^|\s)-O([0-3sgz]|fast)(?=\s|$)", value)
                cu_flags[flags[-1] if flags else "unknown"] += 1
    return name, views, dict(cu_flags), bool(section is not None)


def raw_views(workspace, scratch, test, workers):
    with gzip.open(workspace / "archives/task2-audit-1771760.json.gz", "rt") as f:
        audit = json.load(f)
    by_key = {(r["binary"], r["name"]): r for r in audit["rows"]}
    if len(by_key) != len(audit["rows"]):
        raise ValueError("Repeated legacy sample")
    wanted = defaultdict(set)
    for r in test:
        wanted[r["binary"]].add(r["name"])
    raw = scratch / "elf"
    if extract_inputs(workspace / "data/Dataset-1.zip", raw) != 1000:
        raise ValueError("Dataset count mismatch")
    files = [p for p in raw.glob("*/*") if "-Os_" not in p.name]
    if len(files) != 800:
        raise ValueError("Wrong number of builds")
    # Share the read-only index via fork, with one ELF per work item.
    with multiprocessing.get_context("fork").Pool(min(32, workers)) as pool:
        results = list(pool.imap_unordered(_elf, [(p, wanted[p.name]) for p in files]))
    meta = {n: dict(producer=flags, switches=has_flags) for n, _, flags, has_flags in results}
    by_binary = {n: info for n, info, _, _ in results}
    for r in test:
        key = r["binary"], r["name"]
        prev = by_key[key]
        if (not prev["match"] or any(prev[k] != r[k] for k in ("project", "arch", "opt", "gcc"))):
            raise ValueError(f"Bad match to previous audit: {key}")
        r.update(old_sig=prev["model"], old_norm=prev["norm"], raw_blocks=prev["block"],
                 decoded=prev["decoded"], incomplete=prev["stats"].get("incomplete_blocks", 0))
        v = by_binary[key[0]].get(key[1])
        if v and prev["unique_symbol"]:
            if v[0] != prev["raw"]:
                raise ValueError(f"Symbol bytes disagree: {key}")
            r.update(raw=v[0], pc=v[1], page=v[2], masked=v[3])
    return meta


def evidence(workspace, scratch, workers):
    data = stage_split(workspace / "task2-v2/features", scratch)
    summary, retained = encode_splits(scratch / "outputs", data, workers)
    builds = raw_views(workspace, scratch, retained["test"], workers)
    print("Builds", len(builds), "with producer records", sum(bool(m["producer"]) for m in builds.values()),
          "with recorded switches", sum(m["switches"] for m in builds.values()))
    for a in ARCHES:
        r = [x for x in retained["test"] if x["arch"] == a]
        strict = [x for x in r if x.get("page")]
        print("Strict byte controls", a, {k: ceiling(strict, "sig", k) for k in
                                          ("sig", "masked", "page", "pc", "raw")})
    publish(workspace, "inputs", dict(data=data, summary=summary, builds=builds, splits=retained))
