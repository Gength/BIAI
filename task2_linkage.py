"""Independent ELF-symbol controls for the three ClamAV targets in Task 2.

Run with sbatch audit_task2.sh --linkage. The page-offset control is a
sensitivity check, not a reconstruction of link-time relocation records.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import multiprocessing
import re
import tarfile

import capstone
from elftools.elf.elffile import ELFFile

from audit_task2 import (ElfCode, SplitUnpickler, _NUMBER, fingerprint, json_graph_key,
                         mask_pc, stage_test_split)
from cluster_pipeline import extract_inputs
from task2_report import ceiling, emit, groups


TARGETS = ("libclamav.so.9.0.0", "sigtool", "freshclam")
_ADD = re.compile(r"(x\d+), (x\d+), #(?:0x[0-9a-f]+|\d+)$")
_MEM = re.compile(r"\[(x\d+)(?:, #(?:0x[0-9a-f]+|\d+))?\]$")


def address_sequences(decoder, code, arch="arm64"):
    """Ignore direct PC targets, then likely ADRP consumers, then numeric constants."""
    direct, pages = [], []
    page_regs = {}
    end = 0
    for pos, size, mnemonic, operands in decoder.disasm_lite(code, 0):
        end = pos + size
        text = mask_pc(arch, mnemonic, operands)
        direct.append((mnemonic, text))
        if arch == "x64":
            pages.append((mnemonic, text))
            continue
        # Conservative syntactic window, not a data-flow proof. Skip writeback.
        add = _ADD.fullmatch(text) if mnemonic == "add" else None
        mem = _MEM.search(text) if mnemonic.startswith(("ld", "st")) else None
        base = add[2] if add else mem[1] if mem else None
        if base in page_regs and 0 < pos - page_regs[base] <= 24:
            if add:
                text = f"{add[1]}, {base}, <OFF>"
            elif mem:
                text = text[:mem.start()] + f"[{base}, <OFF>]"
        pages.append((mnemonic, text))
        first = operands.partition(",")[0]
        if mnemonic.startswith("b.") or mnemonic in ("b", "bl", "br", "blr", "ret",
                                                        "cbz", "cbnz", "tbz", "tbnz"):
            page_regs.clear()
        if not mnemonic.startswith("st"):
            page_regs.pop(re.sub("^w", "x", first), None)
        if mnemonic == "adrp":
            page_regs[first] = pos
    if end != len(code):
        return None, None, None
    no_numbers = [(op, _NUMBER.sub("<IMM>", args)) for op, args in pages]
    return direct, pages, no_numbers


def address_views(decoder, code, arch="arm64"):
    """Fingerprint each complete view, leaving undecoded symbols unavailable."""
    return tuple(fingerprint(v) if v is not None else None
                 for v in address_sequences(decoder, code, arch))


def inspect_target(task):
    path, names = task
    elf = ElfCode(path)
    with path.open("rb") as stream:
        image = ELFFile(stream)
        dynamic = image.get_section_by_name(".dynamic")
        deps = sorted(t.needed for t in dynamic.iter_tags("DT_NEEDED")) if dynamic else []
    arch = path.name.split("-", 1)[0]
    decoder = (capstone.Cs(capstone.CS_ARCH_ARM64, capstone.CS_MODE_LITTLE_ENDIAN)
               if arch == "arm64" else capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64))
    items = {}
    for addr, symbols in elf.names.items():
        for n in names.intersection(symbols):
            code = elf.function(addr)
            if code and elf.occurrences[n] == 1:
                items[n] = (sha256(code).hexdigest(), *address_views(decoder, code, arch))
    defined = set(elf.occurrences) if path.name.split("_", 1)[1] in TARGETS else set()
    return path.name, (defined, deps, items)


def compare_symbols(rows, info):
    counts = Counter()
    for g in groups(rows, "project", "name", "gcc", "target").values():
        for a, b in combinations(g, 2):
            assert a["opt"] != b["opt"]
            x, y = (info[r["binary"]][2].get(r["name"]) for r in (a, b))
            if not x or not y:
                counts["ambiguous_or_unavailable"] += 1
                continue
            counts["eligible"] += 1
            if a["norm"] != b["norm"]:
                counts["normalized_different"] += 1
                counts["same_raw_different_norm"] += x[0] == y[0]
            elif x[0] == y[0]:
                counts["identical"] += 1
            elif not x[1] or not y[1]:
                counts["incomplete"] += 1
            elif x[1] == y[1]:
                counts["direct_pc_only"] += 1
            elif x[2] == y[2]:
                counts["possible_page_offset"] += 1
            elif x[3] == y[3]:
                counts["other_numbers"] += 1
            else:
                counts["other_differences"] += 1
    return counts


def numeric_controls(rows, info):
    """Split existing collisions only. Keep the denominator fixed in each comparison."""
    available = []
    for r in rows:
        views = info[r["binary"]][2].get(r["name"])
        if views and views[1] is not None:
            available.append(dict(r, raw=views[0], pc=views[1], page=views[2], masked=views[3]))
    return {f: ceiling(available, "norm", f) for f in ("norm", "masked", "page", "pc", "raw")}


def inspect_linkage(workspace, tmp, workers):
    archive = workspace / "archives/split.tar.gz"
    data = tmp / "elf"
    count = extract_inputs(workspace / "data/Dataset-1.zip", data)
    if count != 1000:
        raise ValueError(f"Dataset mismatch: {count}")
    projects = {p.name: p.parent.name for p in data.glob("*/*")}
    index = stage_test_split(archive, tmp)
    wanted = defaultdict(set)
    rows = []
    with (tmp / "baseline-test.jsonl").open() as stream:
        for i, line in enumerate(stream):
            name, _, gcc, opt, arch, filename = index[i]
            wanted[filename].add(name)
            rows.append(dict(name=name, gcc=gcc, arch=arch, opt=opt, binary=filename, project=projects[filename],
                             target=filename.split("_", 1)[1], norm=json_graph_key(json.loads(line))))
    tasks = [(p, wanted[p.name]) for p in data.glob("*/*") if "-Os_" not in p.name]
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        info = dict(pool.imap_unordered(inspect_target, tasks))
    core = {}
    for arch in ("x64", "arm64"):
        names = [name for name in info if name.startswith(arch + "-") and info[name][0]]
        assert len(names) == 48
        core[arch] = set.intersection(*(info[f][0] for f in names))
        emit("common " + arch, dict(
            members=len(core[arch]),
            dynamic_crypto=sum(any(lib.startswith("libcrypto.") for lib in info[f][1]) for f in names),
            common_prefixes=Counter(n.partition("_")[0] for n in core[arch]).most_common(15)))
        platform = [r for r in rows if r["arch"] == arch]
        emit("full symbol pairs " + arch, compare_symbols(platform, info))
        emit("numeric controls " + arch, numeric_controls(platform, info))
        emit("outside three pairs " + arch,
             compare_symbols([r for r in platform if r["target"] not in TARGETS], info))

    def shared(row):
        return row["target"] in TARGETS and row["name"] in core[row["arch"]]

    with tarfile.open(archive, "r|gz") as src:
        for member in src:
            match = re.fullmatch(r"outputs/task2-(arm64|x64)-(train|val|test)-functions.pkl", member.name)
            if match and member.isfile():
                keys = SplitUnpickler(src.extractfile(member)).load()
                emit(member.name, dict(n=len(keys), common=sum(
                    k[5].split("_", 1)[1] in TARGETS and k[0] in core[k[4]] for k in keys)))
    selected = [r for r in rows if r["arch"] == "arm64"]
    four = [r for g in groups(selected, "norm").values() if len({t["opt"] for t in g}) == 4 for r in g]
    reduced = [r for r in selected if not shared(r)]
    included = [r for r in selected if shared(r)]
    emit("common four-label", dict(n=len(four), common=sum(map(shared, four))))
    emit("common only", ceiling(included, "norm"))
    emit("excluding common", ceiling(reduced, "norm"))
    emit("excluding targets", ceiling([r for r in selected if r["target"] not in TARGETS], "norm"))
    emit("common full symbol pairs", compare_symbols(included, info))
    emit("common numeric controls", numeric_controls(included, info))
    emit("others numeric controls", numeric_controls(reduced, info))
    # For any deterministic classifier the number right on each identical
    # input group is between its smallest and largest label counts.
    classes = [Counter(r["opt"] for r in group) for group in groups(included, "norm").values()]
    emit("common same-input bounds", dict(
        lower=sum(min(c[level] for level in ("O0", "O1", "O2", "O3")) for c in classes),
        upper=sum(max(c.values()) for c in classes)))
