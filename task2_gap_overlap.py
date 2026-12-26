"""Trace exact input matches across held-out groups without changing any split."""
from collections import Counter, defaultdict
import gzip
import json
import multiprocessing
import re

from cluster_pipeline import job_storage
from task2_confusion import ARCHES
from task2_gap import checked_keys, publish, RUN
from task2_gap_inputs import _encode, _setup, _windows
from train_task2_combined import stage_split


def family(name):
    """Heuristic name only, not a proof of source identity."""
    name = re.sub(r"@0x[0-9a-fA-F]+$", "", name)
    return re.sub(r"(?:(?:\.(?:isra|part|constprop|clone)\.\d+)|(?:\.cold(?:\.\d+)?))+$", "", name)


def address_name(name):
    return bool(re.fullmatch(r"(?:sub|loc|fun)_[\da-f]+", family(name), re.I))


def classify(r, matches):
    """Assign the first applicable relationship; the same test row counts once."""
    name, project = r["name"], r["project"]
    same = [t for t in matches if t[0] == project]
    if any(t[1] == name for t in same):
        raise ValueError("Same project and function in train and held-out split")
    if any(family(t[1]) == family(name) for t in same):
        return "same_project_family"
    if any(t[1] == name for t in matches):
        return "other_project_same_name"
    if address_name(name) or any(address_name(t[1]) for t in matches):
        return "address_name"
    if any(t[2] == r["target"] for t in same):
        return "same_target_different_name"
    if same:
        return "same_project_different_target"
    return "different_project_and_name"


def describe(rows, table, families):
    counts, project, common, examples, no_matching_label = Counter(), Counter(), Counter(), {}, Counter()
    potential = Counter()
    for r in rows:
        key = (r["project"], family(r["name"]))
        if key in families:
            potential["same_family"] += 1
            potential["same_family_same_input"] += bool(r["train_counts"])
        if not r["train_counts"]:
            continue
        matches = table[r["arch"], r["sig"]]
        if Counter(t[3] for t in matches) != r["train_counts"]:
            raise ValueError("Inconsistent train signature match")
        relation = classify(r, matches)
        counts[relation] += 1
        project[r["project"]] += 1
        common[r["project"], r["name"]] += 1
        if r["opt"] not in r["train_counts"]:
            no_matching_label[relation] += 1
        examples.setdefault(relation, [r["project"], r["name"], r["binary"], sorted(matches)[:3]])
    return dict(rows=len(rows), seen=sum(counts.values()), categories=counts, projects=project,
                without_matching_label=no_matching_label, common=common.most_common(10),
                examples=examples, potential=potential)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_job", type=int)
    parser.add_argument("--workers", type=int, default=40)
    args = parser.parse_args()
    with job_storage() as (workspace, scratch):
        data = stage_split(workspace / "task2-v2/features", scratch)
        path = workspace / "task2-v2/diagnostics" / f"inputs-{args.input_job}.json.gz"
        with gzip.open(path, "rt") as f:
            reference = json.load(f)
        if reference["data"] != data or reference["run"] != RUN:
            raise ValueError("Different input archives")
        needed = {(r["arch"], r["sig"]) for rows in reference["splits"].values()
                  for r in rows if r["train_counts"]}
        out = scratch / "outputs"
        keys = checked_keys(out, "train")
        projects = json.loads((out / "binary-project-map.json").read_text())
        families = {(projects[k[5]], family(k[0])) for k in keys}
        table = defaultdict(list)
        _setup(out)
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            for batch in pool.imap_unordered(_encode, _windows(out / "baseline-train.jsonl")):
                for i, arch, opt, _, sig, _, _ in batch:
                    if (arch, sig) in needed:
                        name, _, gcc, y, a, binary = keys[i]
                        if (y, a) != (opt, arch):
                            raise ValueError("Mislabeled example")
                        table[arch, sig].append((projects[binary], name, binary.partition("_")[2], y, gcc))
        result = dict(inputs_job=args.input_job, data=data)
        for split, rows in reference["splits"].items():
            result[split] = {}
            for arch in ARCHES:
                stats = describe([r for r in rows if r["arch"] == arch], table, families)
                result[split][arch] = stats
                print(split, arch, json.dumps(stats))
        publish(workspace, "overlap", result)


if __name__ == "__main__":
    main()
