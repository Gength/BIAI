"""Frozen CPU replays of the two Task 2 runs on identical retained samples.

Run through task2_gap.sh on compute nodes. The test pass replays only the
saved decisions. The validation pass also probes OrderCNN normalization.
No fitting, threshold selection or edits to the archived models.
"""
import argparse
from collections import Counter
import copy
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import tempfile

from audit_task2 import SplitUnpickler, json_graph_key
from cluster_pipeline import job_storage
from task2_confusion import ARCHES, LABELS, _extract, _load_models, input_signature
from train_task2_combined import check_bert, digest, stage_split

RUN = "combined-20261224-071314-t49j5P"
BERT_JOB = "1772507"
TASK_JOB = "1792423"
ORIGINAL_JOB = "1733439"


def load_pickle(path):
    with path.open("rb") as f:
        return SplitUnpickler(f).load()


def publish(workspace, label, result):
    dest = workspace / "task2-v2/diagnostics"
    dest.mkdir(exist_ok=True)
    job = os.environ["SLURM_JOB_ID"]
    result.update(job=job, run=RUN)
    target = dest / f"{label}-{job}.json.gz"
    with tempfile.NamedTemporaryFile(dir=dest, delete=False) as f:
        part = Path(f.name)
    try:
        with gzip.open(part, "wt", compresslevel=2) as f:
            json.dump(result, f, separators=(",", ":"), allow_nan=False)
        with gzip.open(part, "rt") as f:
            if json.load(f)["job"] != job:
                raise ValueError("Invalid compressed report")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    print("Saved", target, target.stat().st_size, flush=True)


def stage_models(workspace, root, profile, data):
    bert = "outputs/bert4-pretrain-hf"
    task = "outputs/bert4-task2-hf"
    pre = {f"{bert}/bert-best/{n}" for n in ("pytorch_model.bin", "config.json")}
    weights = {a: f"{task}/CFGFusion-task2-{a}-best.pth" for a in ARCHES}
    if profile == "original":
        archive = workspace / "archives"
        with gzip.open(workspace / "task2-v2/features/validation.json.gz", "rt") as f:
            if digest(archive / "split.tar.gz") != json.load(f)["source_split_sha256"]:
                raise ValueError("Wrong legacy split")
        _extract(archive / "split.tar.gz", root, {
            "outputs/baseline-vocab.txt", "outputs/baseline-test.jsonl",
            "outputs/test-function-idx-mapping.pkl", "outputs/binary-project-map.json",
            *(f"outputs/task2-{a}-test-functions.pkl" for a in ARCHES)})
        _extract(archive / "training.tar.gz", root, pre | set(weights.values()))
    else:
        run = workspace / "task2-v2/runs" / RUN
        _extract(run / "pretrain.tar.gz", root, pre | {f"{bert}/run.json", f"{bert}/train-done.json"})
        meta = json.loads((root / bert / "run.json").read_text())
        if (meta["data"] != data or meta["bert_job"] != BERT_JOB
                or check_bert(root / bert, data) != meta["bert_sha256"]):
            raise ValueError("Pretraining, split and vocabulary do not agree")
        for a in ARCHES:
            _extract(run / f"task2-{a}.tar.gz", root,
                     {weights[a], f"{task}/run-{a}.json", f"{task}/train-done-{a}.json",
                      f"outputs/results/task2-{a}.json"})
            info = json.loads((root / task / f"run-{a}.json").read_text())
            done = json.loads((root / task / f"train-done-{a}.json").read_text())
            if (info != dict(meta, platform=a, task2_job=TASK_JOB) or done["epochs"] != 15):
                raise ValueError(f"{a} has the wrong checkpoint")
            print("Archived H100 result", a, (root / f"outputs/results/task2-{a}.json").read_text())
    return {a: digest(root / w) for a, w in weights.items()}


def checked_keys(outputs, split):
    index = load_pickle(outputs / f"{split}-function-idx-mapping.pkl")
    rows = [None] * len(index)
    for arch in ARCHES:
        for key in load_pickle(outputs / f"task2-{arch}-{split}-functions.pkl"):
            i = index[key]
            name, cc, version, opt, a, binary = key
            if (not 0 <= i < len(rows) or rows[i] is not None or not name or arch != a
                    or opt not in LABELS or cc != "gcc"):
                raise ValueError(f"Inconsistent {split} index {i}")
            parts = binary.partition("_")[0].split("-")
            if parts != [a, cc, parts[2], opt] or float(version) != float(parts[2]):
                raise ValueError(f"Mislabeled build {binary}")
            rows[i] = key
    if None in rows:
        raise ValueError("Incomplete function list")
    return rows


def read_graphs(outputs, split, keep):
    projects = json.loads((outputs / "binary-project-map.json").read_text())
    keys = checked_keys(outputs, split)
    graphs, rows = {}, {}
    with (outputs / f"baseline-{split}.jsonl").open() as f:
        for key, line in zip(keys, f, strict=True):
            if key not in keep:
                continue
            name, _, gcc, opt, arch, binary = key
            row = json.loads(line)
            blocks = row["instruction_blocks"]
            if ((row["opt"], row["arch"]) != (opt, arch)
                    or row["adjacency_matrix"]["shape"] != [len(blocks)] * 2):
                raise ValueError("Incorrect JSONL graph or label")
            norm = json_graph_key(row)
            graphs.setdefault((arch, norm), row)
            rows[key] = dict(name=name, binary=binary, target=binary.partition("_")[2],
                             project=projects[binary], gcc=gcc, arch=arch, opt=opt,
                             nodes=len(blocks), norm=norm)
    if set(rows) != keep:
        raise ValueError("Unequal retained row sets")
    return graphs, rows


def _init(graphs, models, dataset, val_probe, gc_probe):
    global _GRAPHS, _MODELS, _DATASET, _PROBES, _GC
    _GRAPHS, _MODELS, _DATASET, _PROBES, _GC = graphs, models, dataset, val_probe, gc_probe


def gc_validation(bert, dataset, arch, blocks, ids):
    """Fixed validation control: average the frozen GC head's block logits."""
    from models.collatefn import encode_single
    from models.dataset import opt_arch_mapping

    hf_ids, segments, masks = encode_single(dataset.tokenizer, blocks, dataset.seq_len)
    mismatch = ((hf_ids != ids) | (segments != 0)
                | (masks != (ids != dataset.tokenizer.pad_token_id))).any(dim=1)
    pooled = bert.encode_block_embeddings(hf_ids, attention_mask=masks, token_type_ids=segments)
    indices = [opt_arch_mapping[level, arch] for level in LABELS]
    return dict(gc=bert.gc_head(pooled).mean(dim=0)[indices].tolist(),
                encoder_mismatches=int(mismatch.sum()))


def _forward(key):
    import torch
    from models.graph_dataset import _process_graph

    arch = key[0]
    model, head = _MODELS[arch]
    with torch.inference_mode():
        ids, adj = _process_graph(_DATASET, _GRAPHS[key])
        features = []
        if _PROBES:
            hook = model.fusion.register_forward_pre_hook(lambda module, args: features.append(args[0]))
        try:
            scores = head(model([ids], [adj]))[0]
        finally:
            if _PROBES:
                hook.remove()
        out = dict(sig=input_signature(ids, adj), logits=scores.tolist())
        if _PROBES:
            # Only on validation. Change the normalization of the order branch
            # while using the very same semantic/structural vector and head.
            order = _PROBES[arch](adj.to_dense().unsqueeze(0))
            ss = features[0][:, :-order.shape[1]]
            alternative = head(model.fusion(torch.cat([ss, order], dim=1)))[0]
            out["graph_stats"] = alternative.tolist()
            if _GC is not None:
                out.update(gc_validation(_GC, _DATASET, arch, _GRAPHS[key]["instruction_blocks"], ids))
        return key, out


def predict(outputs, graphs, rows, workers, validation):
    import torch
    models, dataset = _load_models(outputs)
    probes = {}
    gc = None
    if validation:
        from models.bert import BERTForPretraining
        gc = BERTForPretraining.from_pretrained(
            str(outputs / "bert4-pretrain-hf/bert-best"), device="cpu").eval()
        for a, (model, _) in models.items():
            copy_cnn = copy.deepcopy(model.order_cnn).eval()
            for layer in copy_cnn.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    # A batch of one native graph uses its own spatial statistics.
                    layer.running_mean = layer.running_var = None
            probes[a] = copy_cnn
    order = sorted(graphs, key=lambda k: -len(graphs[k]["instruction_blocks"]))
    predictions = {}
    print("Rows", len(rows), "normalized graphs", len(order), "vocabulary", dataset.tokenizer.vocab_size)
    with multiprocessing.get_context("fork").Pool(
            workers, initializer=_init, initargs=(graphs, models, dataset, probes, gc)) as pool:
        for i, (key, result) in enumerate(pool.imap_unordered(_forward, order), 1):
            predictions[key] = result
            if i % 5000 == 0:
                print(f"Predicted {i}/{len(order)}", flush=True)
    for row in rows.values():
        row.update(predictions[row["arch"], row["norm"]])
    for arch in ARCHES:
        sub = [r for r in rows.values() if r["arch"] == arch]
        if validation:
            print(arch, "pretraining vs Task 2 input mismatches",
                  sum(r["encoder_mismatches"] for r in sub), "of", sum(r["nodes"] for r in sub))
        for field in ("logits", "graph_stats", "gc") if validation else ("logits",):
            cm = [[0] * 4 for _ in LABELS]
            for r in sub:
                cm[LABELS.index(r["opt"])][max(range(4), key=r[field].__getitem__)] += 1
            print(arch, field, cm, "correct", sum(cm[i][i] for i in range(4)), "of", len(sub))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "test"))
    parser.add_argument("--workers", type=int, default=80)
    args = parser.parse_args()
    with job_storage() as (workspace, scratch):
        new = scratch / "combined"
        data = stage_split(workspace / "task2-v2/features", new)
        keep = set(checked_keys(new / "outputs", args.split))
        counts = Counter(k[4] for k in keep)
        if counts != data["counts"][args.split]:
            raise ValueError("Inconsistent combined split size")
        result = dict(split=args.split, precision="CPU FP32", data=data,
                      task2=TASK_JOB, weights={})
        for profile in (["combined"] if args.split == "val" else ["combined", "original"]):
            print("Profile", profile, "split", args.split, flush=True)
            root = scratch / profile
            result["weights"][profile] = stage_models(workspace, root, profile, data)
            graphs, rows = read_graphs(root / "outputs", args.split, keep)
            predict(root / "outputs", graphs, rows, args.workers, args.split == "val")
            del graphs
            if profile == "combined":
                combined = rows
            else:
                for k, r in rows.items():
                    if any(combined[k][n] != r[n] for n in ("nodes", "project", "opt", "arch")):
                        raise ValueError("Unaligned old and new graph")
                    for field in ("sig", "norm", "logits"):
                        combined[k]["old_" + field] = r[field]
                result["original_task2"] = ORIGINAL_JOB
        result["rows"] = list(combined.values())
        publish(workspace, f"prediction-{args.split}", result)


if __name__ == "__main__":
    main()
