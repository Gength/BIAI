"""Summarize frozen decisions. Label-based group statistics never change predictions."""
from collections import Counter, defaultdict
import gzip
import json
import math

from task2_confusion import ARCHES, LABELS, decision
from task2_gap import RUN, TASK_JOB, publish
from task2_gap_inputs import pairs23, pct
from task2_report import ceiling, groups


def prediction(row, field="logits"):
    scores = row[field]
    if len(scores) != 4 or not all(math.isfinite(x) for x in scores):
        raise ValueError("Expected finite four-class logits")
    return decision(scores)


def accuracy(rows, field="logits"):
    cm = [[0] * 4 for _ in LABELS]
    for row in rows:
        cm[LABELS.index(row["opt"])][prediction(row, field)] += 1
    n = len(rows)
    correct = sum(cm[i][i] for i in range(4))
    return dict(n=n, correct=correct, accuracy=pct(correct, n), matrix=cm,
                recall=[pct(r[i], sum(r)) for i, r in enumerate(cm)],
                swapped=cm[2][3] + cm[3][2])


def decompose(rows, field="logits", signature="sig"):
    """For each group, errors = n - mode_count + mode_count - actual_hits."""
    scores = accuracy(rows, field)
    errors = len(rows) - scores["correct"]
    unavoidable = unavoidable23 = excess = pure_misses = pure = mixed23 = 0
    for g in groups(rows, signature).values():
        pred = {prediction(r, field) for r in g}
        if len(pred) != 1:
            raise ValueError("Different FP32 decisions on one identical graph")
        labels = Counter(r["opt"] for r in g)
        maximum = max(labels.values())
        hits = labels[LABELS[pred.pop()]]
        unavoidable += len(g) - maximum
        unavoidable23 += min(labels["O2"], labels["O3"])
        if labels["O2"] and labels["O3"]:
            mixed23 += labels["O2"] + labels["O3"]
        excess += maximum - hits
        if len(labels) == 1:
            pure += len(g)
            pure_misses += len(g) - hits
    if errors != unavoidable + excess:
        raise ValueError("Error decomposition failed")
    return dict(**scores, errors=errors, unavoidable=unavoidable, unavoidable23=unavoidable23,
                collision23=mixed23, ceiling=pct(len(rows)-unavoidable, len(rows)),
                unavoidable_pct=pct(unavoidable, errors), excess=excess, pure=pure,
                pure_misses=pure_misses, mixed_excess=excess-pure_misses)


def paired_change(rows, before, after, seed=42, repeats=3000):
    """Resample project/name groups within project, keeping GCC/target siblings together."""
    import numpy as np
    aggregate = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    gains = losses = 0
    for r in rows:
        y = LABELS.index(r["opt"])
        change = int(prediction(r, after) == y) - int(prediction(r, before) == y)
        gains += change > 0
        losses += change < 0
        block = aggregate[r["project"]][r["name"]]
        block[0] += change
        block[1] += 1
    rng = np.random.default_rng(seed)
    sums = np.zeros((repeats, 2), dtype=np.int64)
    for project in sorted(aggregate):
        a = np.array([aggregate[project][k] for k in sorted(aggregate[project])])
        for start in range(0, repeats, 128):
            s = sums[start:start+128]
            idx = rng.integers(len(a), size=(len(s), len(a)))
            s += a[idx].sum(axis=1)
    ci = np.percentile(100 * sums[:, 0] / sums[:, 1], [2.5, 97.5])
    return dict(gained=gains, lost=losses, change_pp=pct(gains-losses, len(rows)),
                groups=sum(map(len, aggregate.values())), repeats=repeats, seed=seed,
                ci95_pp=ci.round(4).tolist())


def ranking(pairs, field="logits"):
    """Paired order only. This is not four-class classification accuracy."""
    def score(r):
        return r[field][3] - r[field][2]
    n = len(pairs)
    diffs = [score(b)-score(a) for a, b in pairs]
    wins = sum(d > 0 for d in diffs)
    ties = sum(d == 0 for d in diffs)
    both = sum(prediction(a, field) == 2 and prediction(b, field) == 3 for a, b in pairs)
    same = sum(prediction(a, field) == prediction(b, field) for a, b in pairs)
    return dict(pairs=n, ordered=wins, ties=ties, same_prediction=same, both_correct=both,
                ordered_pct=pct(wins + 0.5*ties, n), both_correct_pct=pct(both, n))


def split_detail(rows):
    by_id = groups(rows, "sig")
    separate = [r for g in by_id.values() if not {"O2", "O3"} <= {x["opt"] for x in g}
                for r in g if r["opt"] in ("O2", "O3")]
    pairs = list(pairs23(rows))
    diff = [(a, b) for a, b in pairs if a["sig"] != b["sig"]]
    result = dict(scores=decompose(rows), no_conflict23=accuracy(separate), pairs=len(pairs),
                  distinct_pairs=ranking(diff), seen=decompose([r for r in rows if r["train_counts"]]),
                  unseen=decompose([r for r in rows if not r["train_counts"]]))
    result["seen_wrong_label_only"] = accuracy(
        [r for r in rows if r["train_counts"] and r["opt"] not in r["train_counts"]])
    complete = [r for g in groups(rows, "project", "target", "gcc", "name").values()
                if {x["opt"] for x in g} == set(LABELS) for r in g]
    result["all_four_builds"] = decompose(complete)
    for field in ("project", "gcc", "size"):
        summary = {}
        for (value,), sub in sorted(groups(rows, field).items()):
            pair_list = list(pairs23(sub)) if field != "size" else []
            s = decompose(sub)
            s["pair_n"] = len(pair_list)
            s["pair_same"] = sum(a["sig"] == b["sig"] for a, b in pair_list)
            summary[value] = s
        result[field] = summary
    return result


def same_cause(a, b):
    """Classify a same-input O2/O3 pair using independent full-symbol views."""
    if a["sig"] != b["sig"]:
        return "distinct_input"
    if not (a.get("raw") and b.get("raw")):
        return "unavailable"
    if a["raw"] == b["raw"]:
        return "raw"
    if not (a.get("pc") and b.get("pc")):
        return "incomplete"
    for field in ("pc", "page", "masked"):
        if a[field] == b[field]:
            return field
    return "remaining"


def test_detail(rows):
    out = split_detail(rows)
    out["old"] = decompose(rows, "old_logits", "old_sig")
    out["new_minus_old"] = paired_change(rows, "old_logits", "logits")
    strict = [r for r in rows if r.get("page")]
    out["strict"] = {k: ceiling(strict, "sig", k) for k in ("sig", "masked", "page", "pc", "raw")}
    out["extra"] = {k: ceiling(rows, k) for k in ("old_sig", "raw_blocks", "decoded")}
    out["incomplete"] = sum(r["incomplete"] > 0 for r in rows)
    out["o23_causes"] = dict(Counter(same_cause(a, b) for a, b in pairs23(rows)))
    strict_pairs = list(pairs23(strict))
    out["strict_pairs"] = len(strict_pairs)
    out["strict_causes"] = dict(Counter(same_cause(a, b) for a, b in strict_pairs))
    out["rank_strict"] = ranking([(a, b) for a, b in strict_pairs if a["sig"] != b["sig"]])
    for key, keep in (("cfg_changed", lambda a,b: a["cfg"] != b["cfg"]),
                      ("tokens_only", lambda a,b: a["cfg"] == b["cfg"] and a["sig"] != b["sig"]),
                      ("newly_distinct", lambda a,b: a["old_sig"] == b["old_sig"] and a["sig"] != b["sig"])):
        out[key] = ranking([(a, b) for a, b in strict_pairs if keep(a,b)])
    out["old_conflict_now_distinct"] = sum(a["sig"] != b["sig"] and a["old_sig"] == b["old_sig"]
                                            for a, b in pairs23(rows))
    out["new_conflict"] = sum(a["sig"] == b["sig"] and a["old_sig"] != b["old_sig"]
                              for a, b in pairs23(rows))
    return out


def join(inputs, predictions, split):
    """Rejoin independently computed tensors and logits by identity, not row order."""
    if (inputs["run"] != RUN or predictions["run"] != RUN or predictions["split"] != split
            or predictions["task2"] != TASK_JOB or predictions["data"] != inputs["data"]):
        raise ValueError("Different dataset, split or models")
    keys = {(r["binary"], r["name"]): r for r in predictions["rows"]}
    if len(keys) != len(predictions["rows"]):
        raise ValueError("Repeated prediction")
    result = []
    for r in inputs["splits"][split]:
        p = keys.pop((r["binary"], r["name"]))
        verify = ("norm", "sig", "arch", "opt", "project", "target", "gcc")
        if split == "test":
            verify += ("old_sig", "old_norm")
        if any(r[k] != p[k] for k in verify):
            raise ValueError(f"Signature or metadata mismatch in {split}")
        n = p["nodes"]
        size = "06-09" if n < 10 else "10-19" if n < 20 else "20-49" if n < 50 else "50+"
        result.append({**r, **p, "size": size})
    if keys:
        raise ValueError("Unmatched predictions")
    return result


def report(workspace, inputs_job, test_job, val_job):
    def load(label, job):
        path = workspace / "task2-v2/diagnostics" / f"{label}-{job}.json.gz"
        with gzip.open(path, "rt") as f:
            value = json.load(f)
        if value["job"] != str(job):
            raise ValueError("Wrong job ID")
        return value
    inputs = load("inputs", inputs_job)
    result = dict(inputs_job=inputs_job, test_job=test_job, val_job=val_job,
                  summary=inputs["summary"], data=inputs["data"])
    builds = inputs["builds"]
    producer = Counter()
    for name, info in builds.items():
        if info["producer"]:
            print("Producer", name, info, flush=True)
            producer.update(info["producer"])
    result["compiler_metadata"] = dict(files=len(builds), cu_flags=producer,
                                       switches=sum(x["switches"] for x in builds.values()))
    annotated = {}
    for split, job in (("val", val_job), ("test", test_job)):
        rows = join(inputs, load("prediction-" + split, job), split)
        annotated[split] = rows
        result[split] = {}
        for arch in ARCHES:
            subset = [r for r in rows if r["arch"] == arch]
            if split == "val":
                metrics = split_detail(subset)
                metrics.update(per_graph_stats=accuracy(subset, "graph_stats"),
                               graph_minus_running=paired_change(subset, "logits", "graph_stats"))
                if "gc" in subset[0]:
                    diff = [(a, b) for a, b in pairs23(subset) if a["sig"] != b["sig"]]
                    metrics.update(gc=accuracy(subset, "gc"), gc_ranking=ranking(diff, "gc"),
                                   encoder=dict(blocks=sum(r["nodes"] for r in subset),
                                                mismatches=sum(r["encoder_mismatches"] for r in subset)))
            else:
                metrics = test_detail(subset)
            if metrics["scores"]["ceiling"] != inputs["summary"][split][arch]["sig"]["upper"]:
                raise ValueError("Ceiling mismatch")
            result[split][arch] = metrics
            for key, value in metrics.items():
                print(split, arch, key, json.dumps(value, sort_keys=True))
    publish(workspace, "summary", result)
    return annotated
