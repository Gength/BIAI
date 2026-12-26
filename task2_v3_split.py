"""Deterministic, group-isolated splits for the third Task 2 experiment.

Each row contains a platform-specific graph signature computed before vocabulary
construction. Any new collisions after mapping unknown tokens can be supplied as
extra row-index links. The caller must rebuild the training vocabulary after a
new split and check its final encoded inputs again.
"""
from collections import Counter, defaultdict
from math import fsum
from random import Random

from task2_gap_overlap import family


_FRACTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}


def _components(rows, links):
    """Union families transitively, even when a signature joins two projects."""
    raw = {}
    for row in rows:
        key = row["project"], row["name"]
        if key not in raw:
            # family() preserves the address in names such as sub_401230.
            raw[key] = (key[0], family(key[1]) or key[1])
    families = {key: i for i, key in enumerate(sorted(set(raw.values())))}
    roots = list(range(len(families)))
    sizes = [1] * len(roots)

    def root(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    def union(a, b):
        a, b = root(a), root(b)
        if a == b:
            return
        if sizes[a] < sizes[b]:
            a, b = b, a
        roots[b] = a
        sizes[a] += sizes[b]

    ids, first = [], {}
    for row in rows:
        i = families[raw[row["project"], row["name"]]]
        ids.append(i)
        sig = row["sig"]
        if not isinstance(sig, str) or not sig:
            raise ValueError("Expected a non-empty graph signature")
        union(i, first.setdefault((row["arch"], sig), i))
    for a, b in links:
        if any(type(x) is not int or not 0 <= x < len(ids) for x in (a, b)):
            raise ValueError("Invalid extra link index")
        union(ids[a], ids[b])

    # The smallest sorted family index names each component regardless of input
    # row order, union order or which representative was chosen by rank.
    canonical = {}
    for i in range(len(families)):
        canonical.setdefault(root(i), i)
    return [canonical[root(i)] for i in ids], raw


def _strata(row):
    a, o, p = row["arch"], row["opt"], row["project"]
    return (("rows",), ("arch", a), ("opt", o), ("project", p),
            ("arch_opt", a, o), ("arch_project", a, p), ("joint", a, p, o))


def _allocate(groups, seed):
    """Place large components first, balancing relative squared count error.

    For a stratum of size N and a split of target fraction f, adding x rows
    changes (count - f*N)^2/(f*N) by (2*count+x)*x/(f*N) - 2*x.
    The final term is identical for every candidate split, so it cancels.
    """
    if len(groups) < len(_FRACTIONS):
        raise ValueError("Need at least three independent components for train/val/test")
    total = Counter()
    for counts in groups.values():
        total.update(counts)
    rng = Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda i: -groups[i]["rows",])
    used = {s: Counter() for s in _FRACTIONS}
    placement = {}
    for n, component in enumerate(order):
        counts = groups[component]
        candidates = list(_FRACTIONS)
        rng.shuffle(candidates)
        empty = [s for s in candidates if not used[s]]
        if len(order) - n == len(empty):
            candidates = empty

        def cost(s):
            return fsum((2 * used[s][k] + x) * x / total[k]
                        for k, x in counts.items()) / _FRACTIONS[s]

        dest = min(candidates, key=cost)
        used[dest].update(counts)
        used[dest]["components",] += 1
        placement[component] = dest
    return placement, used


def _check_keys(assignments, keys, label):
    owners = {}
    for split, key in zip(assignments, keys, strict=True):
        if owners.setdefault(key, split) != split:
            raise RuntimeError(f"{label} crosses split boundaries")
    return len(owners)


def split_rows(rows, seed=42, extra_links=()):
    """Return one assignment per input row and JSON-compatible split statistics.

    Extra links connect indices in the original rows list. No classifier result
    enters the assignment. Class and project counts only serve stratification.
    """
    links = tuple(extra_links)
    ids, raw = _components(rows, links)
    groups = defaultdict(Counter)
    for row, i in zip(rows, ids, strict=True):
        groups[i].update(_strata(row))
    placement, used = _allocate(groups, seed)
    assignments = [placement[i] for i in ids]
    raw_count = _check_keys(assignments, ((r["project"], r["name"]) for r in rows),
                            "project/function")
    families = _check_keys(assignments, (raw[r["project"], r["name"]] for r in rows),
                           "project/family")
    sigs = _check_keys(assignments, ((r["arch"], r["sig"]) for r in rows), "platform/input")
    if any(assignments[a] != assignments[b] for a, b in links):
        raise RuntimeError("Extra link crosses split boundaries")

    stats = dict(seed=seed, fractions=dict(_FRACTIONS), n_rows=len(rows),
                 raw_groups=raw_count, families=families, signatures=sigs,
                 components=len(groups), largest_component=max(c["rows",] for c in groups.values()),
                 extra_links=len(links), cross_split=dict(project_name=0, project_family=0,
                                                          arch_sig=0, extra_links=0),
                 splits={})
    values = {key: sorted({r[key] for r in rows}) for key in ("arch", "opt", "project")}
    for s, counts in used.items():
        entry = dict(n=counts["rows",], fraction=counts["rows",] / len(rows),
                     components=counts["components",])
        for key, levels in values.items():
            entry["by_" + key] = {v: counts[key, v] for v in levels}
        entry["by_arch_opt"] = {
            a: {o: counts["arch_opt", a, o] for o in values["opt"]} for a in values["arch"]}
        entry["by_arch_project"] = {
            a: {p: counts["arch_project", a, p] for p in values["project"]} for a in values["arch"]}
        stats["splits"][s] = entry
    return assignments, stats
