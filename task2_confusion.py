"""Diagnose O2/O3 confusion on the original validation split, with frozen weights.

Run via sbatch task2_confusion.sh. Never open test records or modify a model.
One CPU prediction per normalized graph is weighted by its original frequency.
Equality for the collision analysis uses the actual ordered network inputs.
"""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
from types import SimpleNamespace

from audit_task2 import SplitUnpickler, json_graph_key
from cluster_pipeline import extract_inputs
from task2_clean import build_exclusions, is_excluded


ARCHES = ("x64", "arm64")
LABELS = ("O0", "O1", "O2", "O3")
# Fixed sensitivity points, not a threshold selection rule.
OFFSETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)


def _extract(archive, destination, names):
    remaining = set(names)
    with tarfile.open(archive, "r|gz") as src:
        for member in src:
            if member.name not in remaining:
                continue
            if not member.isfile():
                raise ValueError(f"Expected regular file {member.name}")
            path = destination / member.name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                shutil.copyfileobj(src.extractfile(member), out, 1 << 20)
            remaining.remove(member.name)
    if remaining:
        raise ValueError(f"Missing files: {sorted(remaining)}")


def stage(archives, scratch):
    split = {"outputs/baseline-vocab.txt", "outputs/baseline-val.jsonl",
             "outputs/val-function-idx-mapping.pkl"}
    split.update(f"outputs/task2-{arch}-{part}-functions.pkl"
                 for arch in ARCHES for part in ("train", "val"))
    weights = {"outputs/bert4-pretrain-hf/bert-best/config.json",
               "outputs/bert4-pretrain-hf/bert-best/pytorch_model.bin"}
    weights.update(f"outputs/bert4-task2-hf/CFGFusion-task2-{a}-best.pth" for a in ARCHES)
    _extract(archives / "split.tar.gz", scratch, split)
    _extract(archives / "training.tar.gz", scratch, weights)


def shared_symbols(root, scratch, workers):
    """Determine shared symbols without labels, predictions or test statistics."""
    data = scratch / "binaries"
    if extract_inputs(root / "data/Dataset-1.zip", data) != 1000:
        raise ValueError("Unexpected input count")
    return build_exclusions(data, workers=min(16, workers))


def load_rows(outputs, core):
    def load(name):
        with (outputs / name).open("rb") as f:
            return SplitUnpickler(f).load()

    def label(key, arch):
        if key[4] != arch:
            raise ValueError("Platform mismatch")
        return LABELS.index(key[3]), is_excluded(key, core)

    index = load("val-function-idx-mapping.pkl")
    rows = {}
    train = {}
    for arch in ARCHES:
        # Only the training labels enter the prior correction.
        train[arch] = Counter(label(k, arch)[0] for k in load(f"task2-{arch}-train-functions.pkl"))
        for key in load(f"task2-{arch}-val-functions.pkl"):
            i = index[key]
            if i in rows:
                raise ValueError("Validation key repeated")
            rows[i] = (arch, label(key, arch))
    if len(index) != len(rows):
        raise ValueError("Validation mapping and function lists disagree")
    graphs, frequencies = {}, defaultdict(Counter)
    with (outputs / "baseline-val.jsonl").open() as src:
        for i, line in enumerate(src):
            arch, (y, shared) = rows.pop(i)
            row = json.loads(line)
            if (arch, LABELS[y]) != (row["arch"], row["opt"]):
                raise ValueError(f"Validation label mismatch at row {i}")
            key = arch, json_graph_key(row)
            graphs.setdefault(key, row)
            frequencies[key][y, shared] += 1
    if rows:
        raise ValueError("Validation data ended early")
    return train, graphs, frequencies


def _load_models(outputs):
    import torch
    import bert4_task2 as task

    torch.set_num_threads(1)
    config = task.Config()
    tokenizer = task.AsmTokenizer(vocab_file=str(outputs / "baseline-vocab.txt"))
    net = {}
    for arch in ARCHES:
        path = outputs / "bert4-task2-hf" / f"CFGFusion-task2-{arch}-best.pth"
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        # A paired diagnostic can stage two runs under separate output roots.
        bert = task.BERTForPretraining.from_pretrained(
            str(outputs / "bert4-pretrain-hf/bert-best"), device="cpu")
        model = task.CFGFusionModel(
            bert, d_model=config.d_model, mpnn_readout_dim=config.mpnn_readout_dim,
            cnn_out=config.cnn_out, hidden_dim=config.graph_hidden_dim,
            checkpoint_node_threshold=config.checkpoint_node_threshold,
            order_batch_area_budget=config.order_batch_area_budget)
        head = torch.nn.Linear(config.graph_hidden_dim, config.num_classes)
        model.load_state_dict(ckpt["model"])
        head.load_state_dict(ckpt["classifier"])
        net[arch] = model.eval(), head.eval()
    return net, SimpleNamespace(tokenizer=tokenizer, seq_len=config.seq_len)


def input_signature(ids, adj):
    """Hash the coalesced graph tensors, omitting all sample metadata."""
    digest = sha256()
    for tensor in (ids, adj.indices(), adj.values()):
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _init_worker(graphs, models, dataset):
    global _GRAPHS, _MODELS, _DATASET
    _GRAPHS, _MODELS, _DATASET = graphs, models, dataset


def _predict(key):
    import torch
    from models.graph_dataset import _process_graph

    model, head = _MODELS[key[0]]
    with torch.inference_mode():
        ids, adj = _process_graph(_DATASET, _GRAPHS[key])
        logits = head(model([ids], [adj]))[0]
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite validation logits")
        return key, input_signature(ids, adj), logits.tolist()


def predict(outputs, graphs, frequencies, workers):
    models, dataset = _load_models(outputs)
    order = sorted(graphs, key=lambda k: -len(graphs[k]["instruction_blocks"]))
    grouped = {arch: {} for arch in ARCHES}
    print(f"Evaluating {len(order)} normalized validation graphs")
    with multiprocessing.get_context("fork").Pool(
            workers, initializer=_init_worker, initargs=(graphs, models, dataset)) as pool:
        for i, (key, sig, logits) in enumerate(pool.imap_unordered(_predict, order), 1):
            original, counts = grouped[key[0]].setdefault(sig, (logits, Counter()))
            if original != logits:
                raise ValueError("One input led to multiple predictions")
            counts.update(frequencies[key])
            if i % 2000 == 0:
                print(f"Evaluated {i}/{len(order)}")
    return grouped


def decision(logits, offset=0.0):
    """Change only the O2/O3 decision boundary, keeping O0/O1 decisions fixed."""
    top = max(range(4), key=logits.__getitem__)
    if top < 2:
        return top
    return 3 if logits[3] + offset > logits[2] else 2


def stats(groups, offset=0.0):
    matrix = [[0] * 4 for _ in range(4)]
    for logits, counts in groups:
        p = decision(logits, offset)
        for y, count in counts.items():
            matrix[y][p] += count
    n = sum(map(sum, matrix))
    correct = sum(matrix[y][y] for y in range(4))
    recall = [row[y] / sum(row) if sum(row) else None for y, row in enumerate(matrix)]
    return dict(n=n, correct=correct, matrix=matrix, recall=recall,
                accuracy=correct / n if n else None,
                macro_recall=sum(recall) / 4 if None not in recall else None)


def report(grouped, train):
    # Compute membership in a collision group using validation labels only
    # after prediction. Never feed that membership into the decision rule.
    prior = math.log(train[2] / train[3])
    results = {}
    for name, keep in (("all", None), ("shared", True), ("other", False)):
        seen, collision, separate = [], [], []
        for logits, freq in grouped.values():
            labels = Counter()
            for (y, shared), count in freq.items():
                if keep is None or shared == keep:
                    labels[y] += count
            if not labels:
                continue
            seen.append((logits, labels))
            bucket = collision if labels[2] and labels[3] else separate
            bucket.append((logits, labels))
        if not seen:
            continue
        n23 = sum(c[2] + c[3] for _, c in seen)
        mixed = sum(c[2] + c[3] for _, c in collision)
        unavoidable = sum(min(c[2], c[3]) for _, c in collision)
        results[name] = dict(
            distinct_inputs=len(seen), baseline=stats(seen),
            labels_23=n23, mixed_labels_23=mixed,
            mixed_rate_23=mixed / n23 if n23 else None,
            max_accuracy_23=1 - unavoidable / n23 if n23 else None,
            mixed_inputs=stats(collision), remaining_inputs=stats(separate),
            train_prior=dict(offset=prior, **stats(seen, prior)),
            sensitivity=[dict(offset=d, **stats(seen, d)) for d in OFFSETS])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=40)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or args.workers < 1:
        parser.error("Use sbatch task2_confusion.sh on a compute node")
    workspace = Path(os.environ["BIAI_DATA_ROOT"]).resolve(strict=True)
    tmp = Path(os.environ["TMPDIR"]).resolve(strict=True)
    if (tmp.stat().st_dev == workspace.stat().st_dev or
            not any(tmp.is_relative_to(p) for p in ("/tmp", "/scratch", "/scratchssd"))):
        parser.error("A node-local TMPDIR is required")
    job = os.environ["SLURM_JOB_ID"]
    with tempfile.TemporaryDirectory(dir=tmp, prefix="task2-val-") as directory:
        scratch = Path(directory)
        os.environ.update(BIAI_DATA_ROOT=directory, HF_HOME=directory, XDG_CACHE_HOME=directory)
        stage(workspace / "archives", scratch)
        core = shared_symbols(workspace, scratch, args.workers)
        train, graphs, frequencies = load_rows(scratch / "outputs", core)
        print("Shared symbols", {a: len(core[a]) for a in ARCHES})
        grouped = predict(scratch / "outputs", graphs, frequencies, args.workers)
        result = dict(job=job, split="val", labels=LABELS, precision="CPU FP32", train_counts=train)
        for arch in ARCHES:
            result[arch] = report(grouped[arch], train[arch])
            for group, values in result[arch].items():
                print(arch, group, json.dumps(values, sort_keys=True))

        dest = workspace / "task2-v2" / "confusion"
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / f"validation-{job}.json.gz"
        with tempfile.NamedTemporaryFile(dir=dest, delete=False) as tmp_file:
            partial = Path(tmp_file.name)
        try:
            with gzip.open(partial, "wt", encoding="utf-8") as out:
                json.dump(result, out, sort_keys=True, allow_nan=False)
            with gzip.open(partial, "rt", encoding="utf-8") as check:
                if json.load(check)["job"] != job:
                    raise ValueError("Validation report verification failed")
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
        print("Saved", target)


if __name__ == "__main__":
    main()
