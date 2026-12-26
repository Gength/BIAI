"""Look for per-target library code missed by the three-target intersection.

No dataset is filtered. Match ClamAV functions to independently built reference
libraries before consulting any classifier decisions or held-out labels.
"""
from collections import Counter, defaultdict
import multiprocessing

from cluster_pipeline import extract_inputs
from task2_clean import _defined_names
from task2_confusion import ARCHES
from task2_gap import checked_keys, publish
from task2_gap_metrics import decompose
from task2_linkage import inspect_target
from task2_report import groups
from train_task2_combined import stage_split


def build_key(name):
    prefix, _, target = name.partition("_")
    arch, compiler, version, level = prefix.split("-")
    if compiler != "gcc":
        raise ValueError("Unexpected compiler")
    return arch, target, version, level


def constant_view(views):
    """Require every build, full decoding and one identical address-masked body."""
    if len(views) != 16 or not all(views):
        return None
    return views[0] if len(set(views)) == 1 else None


def inspect(workspace, scratch, workers):
    data = stage_split(workspace / "task2-v2/features", scratch)
    root = scratch / "binaries"
    if extract_inputs(workspace / "data/Dataset-1.zip", root) != 1000:
        raise ValueError("Incomplete ELF archive")
    return inspect_staged(scratch, workers, data)


def inspect_staged(scratch, workers, data):
    """Recompute the per-target rule against an already staged combined split."""
    root = scratch / "binaries"
    rows = {s: checked_keys(scratch / "outputs", s) for s in ("train", "val", "test")}
    wanted = defaultdict(set)
    for ks in rows.values():
        for name, _, _, _, arch, binary in ks:
            wanted[arch, binary.partition("_")[2]].add(name)
    clam = defaultdict(list)
    refs = []
    for path in sorted(root.glob("*/*")):
        arch, target, _, level = build_key(path.name)
        if level == "Os":
            continue
        if path.parent.name == "clamav":
            clam[arch, target].append(path)
        if path.parent.name == "openssl" and target.startswith(("libcrypto.so", "libssl.so")):
            refs.append(path)
    if len(refs) != 64 or len(clam) != 12:
        raise ValueError("Incomplete reference build matrix")
    for paths in clam.values():
        if len({build_key(p.name)[2:] for p in paths}) != 16:
            raise ValueError("Incomplete ClamAV build matrix")
    with multiprocessing.get_context("fork").Pool(min(workers, 32)) as pool:
        files = refs + [p for paths in clam.values() for p in paths]
        symbols = dict(zip(files, pool.map(_defined_names, files), strict=True))
        ref_names = {a: set.union(*(symbols[p] for p in refs if build_key(p.name)[0] == a))
                     for a in ARCHES}
        common = {k: (set.intersection(*(symbols[p] for p in paths)) & wanted[k] & ref_names[k[0]])
                  for k, paths in clam.items()}
        active = {a: set.union(*(names for k, names in common.items() if k[0] == a))
                  for a in ARCHES}
        tasks = [(p, active[build_key(p.name)[0]] if p in refs else common[build_key(p.name)[:2]])
                 for p in files]
        info = dict(pool.imap_unordered(inspect_target, tasks))
    references = defaultdict(set)
    for path in refs:
        arch, library, gcc, opt = build_key(path.name)
        for name, views in info[path.name][2].items():
            for idx in (2, 3):
                if views[idx]:
                    references[arch, name, idx, views[idx]].add((library, gcc, opt))
    confirmed, broad, evidence = set(), set(), {}
    for (arch, target), paths in sorted(clam.items()):
        stats = Counter()
        owners = Counter()
        examples = []
        for name in sorted(common[arch, target]):
            stats["candidates"] += 1
            views = [info[p.name][2].get(name, (None,)*4) for p in paths]
            # A separate, more permissive control also masks all numbers.
            # Do not silently include these candidates in the stricter set.
            relaxed = constant_view([v[3] for v in views])
            if relaxed and (arch, name, 3, relaxed) in references:
                broad.add((arch, target, name))
                stats["masked_numbers_match"] += 1
            body = constant_view([v[2] for v in views])
            if not body:
                continue
            stats["masked_invariant"] += 1
            hits = references.get((arch, name, 2, body))
            if not hits:
                continue
            stats["reference_match"] += 1
            stats["byte_invariant"] += bool(constant_view([v[0] for v in views]))
            owners["/".join(sorted({x[0] for x in hits}))] += 1
            if len(examples) < 3:
                examples.append([name, sorted(hits)[:3]])
            confirmed.add((arch, target, name))
        stats["builds"] = len(paths)
        stats["dynamic_ssl_or_crypto"] = sum(any(
            dep.startswith(("libcrypto.", "libssl.")) for dep in info[p.name][1]) for p in paths)
        record = dict(stats=stats, reference_libraries=owners, examples=examples)
        evidence[arch + "/" + target] = record
        print("Library matches", arch, target, record)
    coverage = {part: Counter((k[4] + "/" + k[5].partition("_")[2]) for k in ks
                              if (k[4], k[5].partition("_")[2], k[0]) in confirmed)
                for part, ks in rows.items()}
    print("Retained library matches by split", coverage)
    coverage_broad = {part: Counter((k[4] + "/" + k[5].partition("_")[2]) for k in ks
                                    if (k[4], k[5].partition("_")[2], k[0]) in broad)
                      for part, ks in rows.items()}
    print("Retained broader matches by split", coverage_broad)
    return confirmed, broad, dict(coverage=coverage, builds=evidence, data=data,
                                  matched_symbols=sorted(confirmed), broader=coverage_broad,
                                  broader_symbols=sorted(broad))


def library_report(workspace, scratch, workers, annotated):
    confirmed, broad, result = inspect(workspace, scratch, workers)
    for split, rows in annotated.items():
        result[split] = {}
        for arch in ARCHES:
            subset = [r for r in rows if r["arch"] == arch]
            matches, other = [], []
            for r in subset:
                hit = (r["arch"], r["target"], r["name"]) in confirmed
                (matches if hit else other).append(r)
            all_four = [r for g in groups(subset, "sig").values()
                        if len({r["opt"] for r in g}) == 4 for r in g]
            relaxed = [r for r in subset if (r["arch"], r["target"], r["name"]) in broad]
            rest = [r for r in subset if (r["arch"], r["target"], r["name"]) not in broad]
            stats = dict(matched=decompose(matches), other=decompose(other),
                         broader=decompose(relaxed), rest=decompose(rest),
                         broader_all_four=sum(
                             (r["arch"], r["target"], r["name"]) in broad for r in all_four),
                         all_four=len(all_four), matched_all_four=sum(
                             (r["arch"], r["target"], r["name"]) in confirmed for r in all_four),
                         seen_in_train=sum(bool(r["train_counts"]) for r in matches),
                         seen_wrong_label_only=sum(bool(r["train_counts"]) and
                                                   r["opt"] not in r["train_counts"] for r in matches))
            result[split][arch] = stats
            print("Library subset", split, arch, stats)
    publish(workspace, "libraries", result)
