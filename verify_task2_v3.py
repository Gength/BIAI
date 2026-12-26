"""Read back the three locally trained model archives on a Slurm CPU node."""
import gzip
import json
import os
import sys
import tempfile
from pathlib import Path

from cluster_pipeline import job_storage
from task2_confusion import _extract, _load_models
from task2_v3_index import validate_run
from train_task2_combined import ARCHS, RANK_WEIGHT, check_bert, digest, stage_repaired


def readback(run, scratch):
    import torch

    data = stage_repaired(run, scratch)
    with gzip.open(run / "data/manifest.json.gz", "rt") as f:
        manifest = json.load(f)
    pre = "outputs/bert4-pretrain-hf"
    _extract(run / "pretrain.tar.gz", scratch, {f"{pre}/{file}" for file in (
        "run.json", "train-done.json", "bert-best/config.json", "bert-best/pytorch_model.bin")})
    meta = json.loads((scratch / pre / "run.json").read_text())
    if meta["data"] != data or meta["bert_sha256"] != check_bert(scratch / pre, data):
        raise ValueError("Archived pretraining inputs or weights do not match")
    summary = dict(data=data, bert_job=meta["bert_job"], bert_sha256=meta["bert_sha256"],
                   pretrain=json.loads((scratch / pre / "train-done.json").read_text()),
                   task2={}, verified_by=os.environ["SLURM_JOB_ID"])
    task = "outputs/bert4-task2-hf"
    for arch in ARCHS:
        files = {f"{task}/run-{arch}.json", f"{task}/train-done-{arch}.json",
                 f"{task}/CFGFusion-task2-{arch}-best.pth", f"outputs/results/task2-{arch}.json",
                 f"outputs/results/task2-{arch}-details.json"}
        _extract(run / f"task2-{arch}.tar.gz", scratch, files)
        info = json.loads((scratch / task / f"run-{arch}.json").read_text())
        if info != dict(meta, platform=arch, task2_job=meta["bert_job"], rank_weight=RANK_WEIGHT):
            raise ValueError("Unexpected source checkpoint or GPU job")
        done = json.loads((scratch / task / f"train-done-{arch}.json").read_text())
        hist = done["history"]
        if ([r["epoch"] for r in hist] != list(range(1, 16)) or done["epochs"] != 15
                or done["rank_weight"] != RANK_WEIGHT
                or any(r["train"]["ranked_pairs"] != data["pairs"]["train"][arch]["used_for_ranking"]
                       or r["val"]["pairs"] != data["pairs"]["val"][arch]["pairs"] for r in hist)):
            raise ValueError("Unexpected epoch or pair coverage")
        best = max(hist, key=lambda x: x["val"]["accuracy"])
        if best["epoch"] != done["best_epoch"] or best["val"]["accuracy"] != done["best_acc"]:
            raise ValueError("Inconsistent best-epoch selection")
        tied = [r["epoch"] for r in hist if r["val"]["accuracy"] == done["best_acc"]]
        result = scratch / f"outputs/results/task2-{arch}"
        detail = json.loads(Path(str(result) + "-details.json").read_text())
        rounded = json.loads(result.with_suffix(".json").read_text())["accuracy"]
        cm = detail["matrix"]
        totals = manifest["split"]["splits"]["test"]["by_arch_opt"][arch]
        if (len(cm) != 4 or any(len(row) != 4 or sum(row) != totals[f"O{i}"]
                               or row[i] / sum(row) != detail["recall"][f"O{i}"]
                               for i, row in enumerate(cm))
                or detail["n"] != sum(map(sum, cm)) or detail["n"] != data["counts"]["test"][arch]
                or detail["correct"] != sum(cm[i][i] for i in range(4))
                or detail["correct"] / detail["n"] != detail["accuracy"]
                or rounded != round(detail["accuracy"], 4)):
            raise ValueError("Test matrix, dataset and reported metrics disagree")
        summary["task2"][arch] = dict(best=best, tied=tied, test=detail,
                                     sha256=digest(scratch / task / f"CFGFusion-task2-{arch}-best.pth"))
        print(arch, json.dumps(summary["task2"][arch], sort_keys=True))
    models, _ = _load_models(scratch / "outputs")
    for arch in ARCHS:
        if not all(torch.isfinite(p).all() for module in models[arch] for p in module.parameters()):
            raise ValueError(f"{arch} contains non-finite parameters")
    summary["archives"] = {str(p.relative_to(run)): digest(p) for p in sorted(run.rglob("*.tar.gz"))}
    return summary


if __name__ == "__main__":
    with job_storage() as (workspace, scratch):
        run = validate_run(workspace, sys.argv[1])
        result = readback(run, scratch)
        target = run / f"results-{result['bert_job']}.json.gz"
        with tempfile.NamedTemporaryFile(dir=run, delete=False) as t:
            tmp = Path(t.name)
        try:
            with gzip.open(tmp, "wt") as f:
                json.dump(result, f, allow_nan=False, sort_keys=True)
            with gzip.open(tmp, "rt") as f:
                if json.load(f) != result:
                    raise ValueError("Summary readback mismatch")
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        print("Verified both model state dicts, metrics, split and shared BERT checkpoint.", target)
