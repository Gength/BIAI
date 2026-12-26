"""Summaries of the Task 2 audit. Every ceiling uses one label per input."""
from collections import Counter, defaultdict
from itertools import combinations
import json


def emit(label, result):
    print(label, json.dumps(result, sort_keys=True))


def groups(rows, *fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[field] for field in fields)].append(row)
    return grouped


def ceiling(rows, *fields):
    by_input = groups(rows, *fields)
    labels = [Counter(r["opt"] for r in grp) for grp in by_input.values()]
    correct = sum(max(counts.values()) for counts in labels)
    conflict = sum(sum(c.values()) for c in labels if len(c) > 1)
    return dict(n=len(rows), distinct=len(by_input), conflicts=conflict,
                correct=correct, upper=round(correct / len(rows) * 100, 4) if rows else None)


def compare_levels(rows):
    """Compare unordered pairs of different optimization levels, holding the build fixed."""
    counts = defaultdict(Counter)
    examples = {}
    for key, group in sorted(groups(rows, "project", "target", "gcc", "name").items()):
        by_level = {r["opt"]: r for r in group}
        if len(by_level) != len(group):
            raise ValueError(f"duplicate build for {key}")
        for opt_a, opt_b in combinations(sorted(by_level), 2):
            a, b = by_level[opt_a], by_level[opt_b]
            flags = Counter(pairs=1)
            for field in ("raw", "block", "decoded", "asm", "pc_masked",
                          "literal_masked", "repair", "norm", "model"):
                flags[field] = int(a[field] == b[field])
            if flags["model"]:
                # First observed equality, conditional on the final inputs colliding.
                cause = next((f for f in ("raw", "block", "decoded", "asm", "pc_masked",
                                           "literal_masked", "repair", "norm", "model")
                              if flags[f]))
                flags["first_" + cause] = 1
                examples.setdefault(cause, [*key, opt_a, opt_b])
            if flags["raw"] and not flags["model"]:
                flags["same_raw_different_model"] = 1
            for name in ("total", opt_a + "/" + opt_b, key[0]):
                counts[name].update(flags)
    return counts, examples


def describe_projects(arch, rows):
    conflicts = [group for group in groups(rows, "model").values()
                 if len({r["opt"] for r in group}) > 1]
    cross = [r for group in conflicts for r in group]
    four = [r for group in conflicts if len({r["opt"] for r in group}) == 4 for r in group]
    emit("conflict projects " + arch, Counter(r["project"] for r in cross))
    emit("four-label projects " + arch, Counter(r["project"] for r in four))
    emit("four-label targets " + arch, Counter(r["target"] for r in four))
    emit("four-label sample names " + arch, Counter(r["name"] for r in four).most_common(25))
    emit("without clamav " + arch, ceiling([r for r in rows if r["project"] != "clamav"], "model"))
    others = [r for r in rows if r["match"] and r["target"] not in
              ("libclamav.so.9.0.0", "sigtool", "freshclam")]
    for field in ("model", "repair", "literal_masked", "pc_masked", "asm"):
        emit(f"outside three {arch} {field}", ceiling(others, "model", field))
    for (project,), group in sorted(groups(rows, "project").items()):
        emit(f"project {arch} {project}", ceiling(group, "model"))
    # Exact name and normalized graph in multiple targets can indicate linked-in code.
    openssl = {(r["name"], r["model"]) for r in rows if r["project"] == "openssl"}
    for tag, sample in (("all", rows), ("conflicts", cross), ("four", four)):
        clam = [r for r in sample if r["project"] == "clamav"]
        emit(f"clamav overlap {arch} {tag}", dict(
            n=len(clam), exact_openssl=sum((r["name"], r["model"]) in openssl for r in clam),
            multi_target=sum(len(g) for g in groups(clam, "name", "model").values()
                             if len({r["target"] for r in g}) > 1)))


def report(files, rows):
    for arch in ("x64", "arm64"):
        binaries = [f for f in files if f["arch"] == arch]
        selected = [r for r in rows if r["arch"] == arch]
        matched = [r for r in selected if r["match"]]
        sized = [r for r in matched if r["raw"] is not None]
        strict = [r for r in sized if r.get("unique_symbol")]
        emit("coverage " + arch, dict(files=len(binaries), rows=len(selected),
                                      matched=len(matched), sized=len(sized), strict=len(strict)))
        emit("mismatched examples " + arch,
             [(r["binary"], r["name"]) for r in selected if not r["match"]][:4])
        for field in ("file_hash", "text_hash"):
            equal = Counter()
            repeated = set()
            for group in groups(binaries, "project", "target", "gcc").values():
                for a, b in combinations(group, 2):
                    if a[field] == b[field]:
                        equal["/".join(sorted((a["opt"], b["opt"])))] += 1
                        repeated.update([a["binary"], b["binary"]])
            emit(field + " " + arch, equal)
            emit(field + " repeated " + arch, dict(
                files=len(repeated), test_rows=sum(r["binary"] in repeated for r in selected),
                targets=sorted({b["target"] for b in binaries if b["binary"] in repeated})))
        emit("counters " + arch, sum((Counter(r["stats"]) for r in matched), Counter()))
        emit("errors " + arch, sum((Counter(r["errors"]) for r in matched), Counter()))
        emit("affected rows " + arch, Counter(k for r in matched for k, v in r["stats"].items() if v))
        emit("gaps " + arch, dict(
            only_nops=sum(r["padding_only"] for r in sized),
            non_nops=sum(bool(r["stats"]["uncovered_bytes"]) and not r["padding_only"] for r in sized),
            non_nop_group_bytes=sum(r["stats"]["uncovered_bytes"] for r in sized if not r["padding_only"])))
        emit("invalid examples " + arch, Counter(r["example_error"] for r in matched
                                                  if r["example_error"]).most_common(6))
        for field in ("original", "model"):
            emit(arch + " all " + field, ceiling(selected, field))
        for field in ("block", "decoded", "asm", "pc_masked", "literal_masked",
                      "repair", "norm", "model"):
            emit(arch + " matched " + field, ceiling(matched, field))
            if field != "model":
                emit(arch + " refine model with " + field, ceiling(matched, "model", field))
        for field in ("raw", "block", "asm", "norm"):
            emit(arch + " sized " + field, ceiling(sized, field))
        emit(arch + " sized joint raw and model", ceiling(sized, "raw", "model"))
        emit(arch + " sized joint raw and blocks", ceiling(sized, "raw", "block"))
        describe_projects(arch, selected)
        pairs, examples = compare_levels(strict)
        for name, result in sorted(pairs.items()):
            emit(f"pairs {arch} {name}", result)
        emit("pair examples " + arch, examples)
