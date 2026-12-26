"""Audit Task 2 on node-local scratch. Use sbatch audit_task2.sh.

Re-run the same CFGFast extraction on our own test split. Never execute an
ELF or train on the audit. Retain only fingerprints, counts and join keys.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import logging
import multiprocessing
import os
from pathlib import Path
import pickle
import re
import shutil
import tarfile
import tempfile
from types import SimpleNamespace

from elftools.elf.elffile import ELFFile

from cluster_pipeline import extract_inputs


def fingerprint(obj):
    return sha256(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def graph_key(blocks, edges):
    return fingerprint([blocks, edges])


def json_graph_key(row):
    adj = row["adjacency_matrix"]
    assert all(v == 1 for v in adj["data"])
    return graph_key(row["instruction_blocks"], sorted(zip(adj["row"], adj["col"])))


class SplitUnpickler(pickle.Unpickler):
    """The project's own function lists and mappings contain primitives only."""
    def find_class(self, module, name):
        raise pickle.UnpicklingError("unexpected global in the split metadata")


def stage_test_split(archive, tmp):
    wanted = {"baseline-vocab.txt", "baseline-test.jsonl", "test-function-idx-mapping.pkl",
              "task2-x64-test-functions.pkl", "task2-arm64-test-functions.pkl"}
    with tarfile.open(archive, "r|gz") as src:
        for member in src:
            name = Path(member.name).name
            if name in wanted and member.name == "outputs/" + name and member.isfile():
                with (tmp / name).open("xb") as dst:
                    shutil.copyfileobj(src.extractfile(member), dst, 1 << 20)
    def load(name):
        with (tmp / name).open("rb") as stream:
            return SplitUnpickler(stream).load()
    index = load("test-function-idx-mapping.pkl")
    rows = {}
    for arch in ("x64", "arm64"):
        for key in load(f"task2-{arch}-test-functions.pkl"):
            assert key[4] == arch and index[key] not in rows
            rows[index[key]] = key
    assert len(rows) == len(index)
    return rows


def expected_rows(tmp, keys):
    # Compare against both the archived normalized graph and the actual
    # network input (ordered 128-token rows and coalesced adjacency).
    from models.graph_dataset import _process_graph
    from models.tokenizer import AsmTokenizer
    tok = AsmTokenizer(vocab_file=str(tmp / "baseline-vocab.txt"))
    tok._tokenize = lru_cache(maxsize=25000)(tok._tokenize)
    ds = SimpleNamespace(tokenizer=tok, seq_len=128)
    memo, result = {}, {}
    with (tmp / "baseline-test.jsonl").open() as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            assert (row["opt"], row["arch"]) == keys[i][3:5]
            normalized = json_graph_key(row)
            if normalized not in memo:
                ids, adj = _process_graph(ds, row)
                digest = sha256()
                for tensor in (ids, adj.indices(), adj.values()):
                    digest.update(str(tuple(tensor.shape)).encode())
                    digest.update(tensor.numpy().tobytes())
                memo[normalized] = digest.hexdigest()
            result[i] = (normalized, memo[normalized])
    assert len(result) == len(keys)
    return result


class ElfCode:
    """Read original file bytes, without loader patches, rebasing or execution."""
    def __init__(self, path):
        self.data = path.read_bytes()
        self.symbols = defaultdict(set)
        self.names = defaultdict(set)
        with path.open("rb") as stream:
            elf = ELFFile(stream)
            self.loads = [(s["p_vaddr"], s["p_vaddr"] + s["p_filesz"], s["p_offset"])
                          for s in elf.iter_segments() if s["p_type"] == "PT_LOAD" and s["p_flags"] & 1]
            self.text = sha256(elf.get_section_by_name(".text").data()).hexdigest()
            self.machine = elf["e_machine"]
            self.debug = elf.has_dwarf_info(strict=True)
            for section in (".symtab", ".dynsym"):
                table = elf.get_section_by_name(section)
                if table is None:
                    continue
                for sym in table.iter_symbols():
                    if (sym["st_info"]["type"] == "STT_FUNC" and sym["st_size"] > 0
                            and sym["st_shndx"] != "SHN_UNDEF"):
                        self.symbols[sym["st_value"]].add(sym["st_size"])
                        self.names[sym["st_value"]].add(sym.name)
        self.occurrences = Counter(n for names in self.names.values() for n in names)

    def read(self, address, size):
        for start, end, offset in self.loads:
            if start <= address and address + size <= end:
                pos = offset + address - start
                return self.data[pos:pos + size]
        return None

    def function(self, address):
        sizes = self.symbols.get(address, ())
        if len(sizes) == 1:
            return self.read(address, next(iter(sizes)))
        return None


# Diagnostic alternatives only. Re-decoding at address zero keeps branch
# displacements comparable without including the ELF's load address.
_NUMBER = re.compile(r"(?<![\w.])#?-?(?:0x[0-9a-f]+|\d+)(?![\w.])", re.I)
_RIP = re.compile(r"\b(rip|eip)\s*[+-]\s*(?:0x[0-9a-f]+|\d+)", re.I)


def mask_pc(arch, mnemonic, operands):
    if arch == "x64":
        operands = _RIP.sub(r"\1 + <REL>", operands)
        direct = mnemonic.startswith(("j", "loop")) or mnemonic in ("call", "xbegin")
    else:
        direct = (mnemonic.startswith("b.") or mnemonic in
                  ("b", "bl", "cbz", "cbnz", "tbz", "tbnz", "adr", "adrp", "ldr", "ldrsw", "prfm"))
    prefix, comma, last = operands.rpartition(", ")
    if direct and _NUMBER.fullmatch(last):
        return prefix + comma + "<REL>"
    return operands


def audit_function(arch, func, key, cfg, elf, bias, norm_func, decoder, blocks):
    stats = Counter()
    errors = Counter()
    covered = []
    code = elf.function(func.addr - bias)
    variants = defaultdict(list)
    addresses = []
    example_error = None
    for block in sorted(blocks, key=lambda x: x.addr):
        try:
            insns = block.capstone.insns
        except Exception as exc:
            stats["failed_blocks"] += 1
            errors[type(exc).__name__] += 1
            continue
        addresses.append(block.addr)
        loaded = bytes(block.bytes[:block.size])
        raw = elf.read(block.addr - bias, block.size)
        if raw is None:
            stats["unmapped_blocks"] += 1
            raw = loaded
        stats["changed_blocks"] += raw != loaded
        stats["block_bytes"] += len(raw)
        decoded = b"".join(bytes(i.bytes) for i in insns)
        stats["decoded_bytes"] += len(decoded)
        stats["incomplete_blocks"] += decoded != loaded
        stats["empty_blocks"] += not insns
        if code is not None:
            start = max(block.addr - func.addr, 0)
            end = min(block.addr + block.size - func.addr, len(code))
            if start < end:
                covered.append((start, end))
        # Include block boundaries, but never feed a symbol name/address into a graph key.
        variants["block"].append(raw.hex())
        variants["decoded"].append(decoded.hex())
        asm, pc_masked, literal_masked, norm, repair = [], [], [], [], []
        independent = list(decoder.disasm_lite(raw, 0))
        stats["redecode_mismatch"] += (
            [(n, op) for _, n, op, _ in independent] != [(i.size, i.mnemonic) for i in insns])
        for _, _, mnemonic, operands in independent:
            asm.append((mnemonic, operands))
            pc_masked.append((mnemonic, mask_pc(arch, mnemonic, operands)))
            literal_masked.append((mnemonic, _NUMBER.sub("<IMM>", pc_masked[-1][1])))
        for insn in insns:
            stats["instructions"] += 1
            try:
                text = norm_func(insn, 64)
                fixed = text
            except Exception as exc:
                stats["invalid"] += 1
                errors[f"{type(exc).__name__}: {exc}"] += 1
                text = fixed = "invalid"
                if arch == "arm64" and isinstance(exc, AttributeError) and "scale" in str(exc):
                    stats["scale_errors"] += 1
                    fixed = insn.mnemonic + " " + _NUMBER.sub("<IMM>", insn.op_str)
                    if example_error is None:
                        example_error = fixed
            norm.append(text)
            repair.append(fixed)
        variants["asm"].append(asm)
        variants["pc_masked"].append(pc_masked)
        variants["literal_masked"].append(literal_masked)
        variants["norm"].append(" ".join(norm))
        variants["repair"].append(" ".join(repair))

    index = {addr: i for i, addr in enumerate(addresses)}
    edges = sorted({(i, index[s.addr]) for addr, i in index.items()
                    for s in getattr(cfg.model.get_any_node(addr), "successors", ())
                    if s.addr in index})
    stats["blocks"] = len(addresses)
    entry = dict(i=key, stats=dict(stats), errors=dict(errors), example_error=example_error,
                 raw=None, symbol_match=False, unique_symbol=False, padding_only=False)
    if code is not None:
        entry["raw"] = sha256(code).hexdigest()
        entry["symbol_match"] = func.name in elf.names[func.addr - bias]
        entry["unique_symbol"] = entry["symbol_match"] and elf.occurrences[func.name] == 1
        end = 0
        gaps = []
        for lo, hi in sorted(covered) + [(len(code), len(code))]:
            if lo > end:
                gaps.append(code[end:lo])
            end = max(hi, end)
        stats["symbol_bytes"] = len(code)
        stats["uncovered_bytes"] = sum(map(len, gaps))
        entry["padding_only"] = bool(gaps) and all(only_nops(decoder, gap) for gap in gaps)
        entry["stats"] = dict(stats)
    entry.update({name: graph_key(blocks, edges) for name, blocks in variants.items()})
    return entry


def only_nops(decoder, data):
    ins = list(decoder.disasm_lite(data, 0))
    return sum(i[1] for i in ins) == len(data) and all(i[2] == "nop" for i in ins)


def audit_binary(task):
    import angr
    import capstone
    from normalize_instr import (MIN_INSTRUCTION_BLOCK_SIZE, MAX_INSTRUCTION_BLOCK_SIZE,
                                 normalize_instruction_assembly_code)

    path, wanted = task
    arch, compiler, version, opt = path.name.split("_", 1)[0].split("-")
    target = path.name.split("_", 1)[1]
    elf = ElfCode(path)
    assert elf.machine == {"x64": "EM_X86_64", "arm64": "EM_AARCH64"}[arch]
    header = dict(binary=path.name, project=path.parent.name, arch=arch, target=target,
                  gcc=version, opt=opt, file_hash=sha256(elf.data).hexdigest(),
                  text_hash=elf.text, symbols=len(elf.symbols), debug=elf.debug)
    if not wanted:
        return header, []
    project = angr.Project(str(path), auto_load_libs=False)
    cfg = project.analyses.CFGFast()
    obj = project.loader.main_object
    bias = obj.mapped_base - obj.linked_base
    decoder = (capstone.Cs(capstone.CS_ARCH_ARM64, capstone.CS_MODE_LITTLE_ENDIAN)
               if arch == "arm64" else capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64))
    names = {re.sub(r"@0x[0-9a-f]+$", "", n) for n in wanted}
    seen = set()
    rows = []
    for address, func in cfg.functions.items():
        if func.name not in names:
            continue
        blocks = list(func.blocks)
        if not MIN_INSTRUCTION_BLOCK_SIZE <= len(blocks) <= MAX_INSTRUCTION_BLOCK_SIZE:
            continue
        name = f"{func.name}@{address:#x}" if func.name in seen else func.name
        seen.add(func.name)
        if name not in wanted:
            continue
        row = audit_function(arch, func, wanted[name], cfg, elf, bias,
                             normalize_instruction_assembly_code, decoder, blocks)
        rows.append(row)
    return header, rows


def collect(workspace, tmp, workers):
    import angr
    import capstone
    from normalize_instr import normalize_instruction_assembly_code  # preload for fork workers
    print(f"angr {angr.__version__}, capstone {capstone.__version__}, workers {workers}")
    data = tmp / "data"
    count = extract_inputs(workspace / "data/Dataset-1.zip", data)
    if count != 1000:
        raise ValueError(f"expected 1000 inputs, got {count}")
    keys = stage_test_split(workspace / "archives/split.tar.gz", tmp)
    wanted = defaultdict(dict)
    for i, key in keys.items():
        name, cc, version, opt, arch, filename = key
        prefix = filename.split("_", 1)[0].split("-")
        assert prefix == [arch, cc, prefix[2], opt] and float(version) == float(prefix[2])
        assert name not in wanted[filename]
        wanted[filename][name] = i
    files = sorted((p for p in data.glob("*/*") if "-Os_" not in p.name),
                   key=lambda p: -p.stat().st_size)
    assert len(files) == 800 and not set(wanted).difference(p.name for p in files)
    print(f"Inputs verified. {len(keys)} test rows from {len(wanted)} distinct binaries.")
    headers, current = {}, {}
    tasks = [(p, wanted.get(p.name, {})) for p in files]
    # Do not initialize PyTorch until after forking the CFG workers.
    with multiprocessing.get_context("fork").Pool(workers, maxtasksperchild=12) as pool:
        for i, (header, rows) in enumerate(pool.imap_unordered(audit_binary, tasks), 1):
            headers[header["binary"]] = header
            for record in rows:
                assert record["i"] not in current
                current[record["i"]] = record
            if i % 25 == 0 or i == 1:
                print(f"[audit] {i}/{len(tasks)} files, {len(current)}/{len(keys)} rows")
    expected = expected_rows(tmp, keys)
    rows = []
    for i, key in keys.items():
        name, _, version, opt, arch, binary = key
        record = current.get(i, {"i": i})
        original, model = expected[i]
        record.update(name=name, binary=binary, project=headers[binary]["project"],
                      target=headers[binary]["target"], gcc=version, arch=arch, opt=opt,
                      original=original, model=model, match=record.get("norm") == original)
        rows.append(record)
    print(f"Exact archived CFG matches: {sum(r['match'] for r in rows)}/{len(rows)}")
    output = workspace / "archives" / f"task2-audit-{os.environ['SLURM_JOB_ID']}.json.gz"
    with gzip.open(tmp / "rows.json.gz", "wt", compresslevel=2) as dst:
        json.dump({"binaries": list(headers.values()), "rows": rows}, dst, separators=(",", ":"))
    with (tmp / "rows.json.gz").open("rb") as src, output.open("xb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    print(f"Audit evidence: {output} ({output.stat().st_size} bytes)")
    return list(headers.values()), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=40)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report", type=int, help="read a completed audit by Slurm job number")
    mode.add_argument("--linkage", action="store_true", help="audit shared ClamAV code without angr")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Use sbatch audit_task2.sh")
    workspace = Path(os.environ["BIAI_DATA_ROOT"]).resolve(strict=True)
    scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
    if (not any(scratch.is_relative_to(p) for p in ("/tmp", "/scratch", "/scratchssd"))
            or scratch.stat().st_dev == workspace.stat().st_dev):
        raise SystemExit("A private node-local TMPDIR is required")
    with tempfile.TemporaryDirectory(dir=scratch, prefix="audit-task2-") as directory:
        os.environ.update(BIAI_DATA_ROOT=directory, HF_HOME=directory, XDG_CACHE_HOME=directory)
        logging.disable(logging.CRITICAL)
        if args.linkage:
            from task2_linkage import inspect_linkage
            inspect_linkage(workspace, Path(directory), args.workers)
            return
        if args.report:
            with gzip.open(workspace / "archives" / f"task2-audit-{args.report}.json.gz", "rt") as src:
                data = json.load(src)
            files, rows = data["binaries"], data["rows"]
        else:
            files, rows = collect(workspace, Path(directory), args.workers)
        from task2_report import report
        report(files, rows)


if __name__ == "__main__":
    main()
