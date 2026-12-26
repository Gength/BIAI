"""Audit producer coverage and changed operands among same-input O2/O3 pairs."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import multiprocessing
from pathlib import Path
import re

import capstone
from elftools.elf.elffile import ELFFile

from audit_task2 import ElfCode, fingerprint
from cluster_pipeline import extract_inputs, job_storage
from task2_confusion import ARCHES
from task2_gap import RUN, checked_keys, publish
from task2_gap_inputs import pairs23
from task2_gap_libraries import build_key
from task2_gap_metrics import same_cause
from task2_linkage import address_sequences
from train_task2_combined import stage_split


def debug_units(path, elf):
    if not elf.debug:
        return []
    found = []
    with path.open("rb") as f:
        binary = ELFFile(f)
        for cu in binary.get_dwarf_info().iter_CUs():
            top = cu.get_top_DIE().attributes
            def string(name):
                return top[name].value.decode(errors="replace") if name in top else ""
            names = set()
            for die in cu.iter_DIEs():
                if die.tag != "DW_TAG_subprogram":
                    continue
                addr = die.attributes.get("DW_AT_low_pc")
                if addr is not None:
                    names.update(elf.names.get(addr.value, ()))
            flags = re.findall(r"(?:^|\s)-O([0-3sgz]|fast)(?=\s|$)", string("DW_AT_producer"))
            found.append((Path(string("DW_AT_name")).name, flags, sorted(names)))
    return found


def data_locations(instructions, arch, sections, data):
    """Conservative location probe. Retain only section, offset and a short comparison key.

    Follow simple straight-line ADRP definitions beyond the old six-insn window.
    No register-alias propagation, no control-flow joins, no code execution.
    """
    locations, pages = {}, {}
    for i, (_, _, op, args) in enumerate(instructions):
        candidate = None
        if arch == "x64" and op in ("mov", "cmp"):
            immediate = re.search(r", (0x[0-9a-f]+)$", args)
            if immediate:
                candidate = int(immediate[1], 16)
        if arch == "arm64":
            add = re.fullmatch(r"x\d+, (x\d+), #(0x[0-9a-f]+|\d+)", args) if op == "add" else None
            mem = (re.search(r"\[(x\d+), #(0x[0-9a-f]+|\d+)\]$", args)
                   if op.startswith(("ld", "st")) else None)
            src = add or mem
            if src and src[1] in pages:
                candidate = pages[src[1]] + int(src[2], 0)
            if (op.startswith("b.") or op in {"b", "bl", "br", "blr", "ret",
                                               "cbz", "cbnz", "tbz", "tbnz"}):
                pages.clear()
            if not op.startswith("st"):
                pages.pop(re.sub("^w", "x", args.partition(",")[0]), None)
                if op.startswith("ldp"):
                    pages.pop(re.sub("^w", "x", args.split(", ")[1]), None)
            if op == "adrp":
                reg, page = args.split(", ")
                pages[reg] = int(page.lstrip("#"), 0)
        if candidate is not None:
            for name, lo, hi, offset in sections:
                if lo <= candidate < hi:
                    pos = offset + candidate - lo
                    sample = data[pos:pos+16] if candidate + 16 <= hi else b""
                    locations[i] = (name, candidate - lo, sample)
                    break
    return locations


def read_symbols(path, names):
    elf = ElfCode(path)
    arch = build_key(path.name)[0]
    decoder = (capstone.Cs(capstone.CS_ARCH_ARM64, capstone.CS_MODE_LITTLE_ENDIAN)
               if arch == "arm64" else capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64))
    with path.open("rb") as f:
        sections = [(s.name, s["sh_addr"], s["sh_addr"]+s["sh_size"], s["sh_offset"])
                    for s in ELFFile(f).iter_sections() if s["sh_type"] == "SHT_PROGBITS"
                    and s.name.startswith((".rodata", ".data", ".got"))]
    values = {}
    for address, symbols in elf.names.items():
        for name in symbols & names:
            code = elf.function(address)
            if code and elf.occurrences[name] == 1:
                views = address_sequences(decoder, code, arch)
                if views[1] is not None:
                    locations = data_locations(decoder.disasm_lite(code, address), arch, sections, elf.data)
                    values[name] = (views, locations)
    return values, debug_units(path, elf)


def kind(arch, op, args):
    if arch == "arm64":
        if op == "add" and re.fullmatch(r"x\d+, x\d+, #(?:0x[0-9a-f]+|\d+)", args):
            return "add_nonstack"
        if re.search(r"\[(?:sp|x29)(?:,|\])", args):
            return "sp_or_fp_mem"
        if op.startswith(("ld", "st")) and "[x" in args:
            return "other_base_mem"
    elif op == "nop":
        return "nop"
    elif "[" in args:
        return "sp_or_fp_mem" if re.search(r"\[(?:rsp|rbp)", args) else "other_base_mem"
    return "other"


def examine(task):
    p, q, pairs = task
    arch = build_key(p.name)[0]
    symbols = {r[0] for r in pairs}
    before, dbg_p = read_symbols(p, symbols)
    after, dbg_q = read_symbols(q, symbols)
    summary = defaultdict(Counter)
    for name, sig1, sig2 in pairs:
        (_, a, x), loc_a = before[name]
        (_, b, y), loc_b = after[name]
        if x != y or (fingerprint(a), fingerprint(b)) != (sig1, sig2) or a == b:
            raise ValueError(f"Different decode on replay for {p.name}/{name}")
        kinds = set()
        evidence = []
        for i, ((op, u), (_, v)) in enumerate(zip(a, b, strict=True)):
            if u == v:
                continue
            category = kind(arch, op, u)
            kinds.add(category)
            summary["changed_mnemonics"][op] += 1
            summary["changed_sites"][category] += 1
            if i in loc_a and i in loc_b and loc_a[i][0] == loc_b[i][0]:
                a_section, off, sample = loc_a[i]
                summary["same_section_sites"][a_section] += 1
                same_bytes = len(set(sample)) > 1 and sample == loc_b[i][2]
                evidence.append(2 if same_bytes else 1)
                summary["location_signals"]["same_relative_offset"] += off == loc_b[i][1]
                summary["location_signals"]["same_nonconstant_16B"] += same_bytes
            else:
                evidence.append(0)
        summary["location_pairs"]["all_same_section"] += min(evidence) >= 1
        summary["location_pairs"]["all_same_nonconstant_16B"] += min(evidence) == 2
        summary["location_pairs"]["some_same_section"] += max(evidence) >= 1
        summary["pair_kinds"]["+".join(sorted(kinds))] += 1
    return arch, summary, [(p.name, dbg_p), (q.name, dbg_q)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_job", type=int)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    with job_storage() as (workspace, scratch):
        with gzip.open(workspace / f"task2-v2/diagnostics/inputs-{args.input_job}.json.gz", "rt") as f:
            data = json.load(f)
        if data["run"] != RUN or data["data"] != stage_split(workspace / "task2-v2/features", scratch):
            raise ValueError("Wrong run")
        dataset = scratch / "dataset"
        if extract_inputs(workspace / "data/Dataset-1.zip", dataset) != 1000:
            raise ValueError("Input count mismatch")
        files = {p.name: p for p in dataset.glob("*/*")}
        cases = defaultdict(list)
        for arch in ARCHES:
            for a, b in pairs23([r for r in data["splits"]["test"] if r["arch"] == arch]):
                if same_cause(a, b) == "masked":
                    cases[a["binary"], b["binary"]].append((a["name"], a["page"], b["page"]))
        for binary, vals in data["builds"].items():
            if vals["producer"] and "-O2_" in binary:
                cases.setdefault((binary, binary.replace("-O2_", "-O3_")), [])
        tasks = [(files[a], files[b], wanted) for (a, b), wanted in cases.items()]
        debug = {}
        stats = {a: defaultdict(Counter) for a in ARCHES}
        with multiprocessing.get_context("fork").Pool(min(32, args.workers)) as pool:
            for arch, summary, dbg in pool.imap_unordered(examine, tasks):
                for key, counts in summary.items():
                    stats[arch][key].update(counts)
                debug.update((n, u) for n, u in dbg if u)
        for binary, vals in data["builds"].items():
            if vals["producer"] and binary not in debug:
                path = files[binary]
                debug[binary] = debug_units(path, ElfCode(path))
        names = {(binary, n) for binary, units in debug.items() for _, _, funcs in units for n in funcs}
        coverage = {}
        for split in ("train", "val", "test"):
            keys = checked_keys(scratch / "outputs", split)
            coverage[split] = Counter(k[4] for k in keys if (k[5], k[0]) in names)
        units = Counter((build_key(b)[0], fn, tuple(flags), len(funcs))
                        for b, rows in debug.items() for fn, flags, funcs in rows)
        print("DWARF units", units)
        print("Mapped named subprograms", len(names), "dataset matches", coverage)
        for a in ARCHES:
            print("Numeric differences", a, json.dumps(stats[a], sort_keys=True))
        publish(workspace, "operands", dict(inputs_job=args.input_job, changes=stats, debug=debug, coverage=coverage))


if __name__ == "__main__":
    main()
