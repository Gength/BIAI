"""One isolated GPU stage for the combined or repaired Task 2 dataset."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import tarfile

from cluster_pipeline import _regular_member, job_storage, save_archive

ARCHS = ("x64", "arm64")
BERT_DIR = "bert4-pretrain-hf"
RANK_WEIGHT = 0.2


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_split(features, scratch):
    """Only our verified combined archive is eligible, never the legacy split."""
    with gzip.open(features / "validation.json.gz", "rt") as f:
        report = json.load(f)
    profile = report["profiles"]["combined"]
    source = features / "combined/split.tar.gz"
    if digest(source) != profile["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {source}")
    counts = {s: {a: report["splits"][s][a] for a in ARCHS}
              for s in ("train", "val", "test")}
    vocab_hash = unpack_split(source, scratch, profile["vocab"])
    return dict(profile="combined", split_sha256=profile["sha256"],
                vocab_sha256=vocab_hash, vocab_size=profile["vocab"], counts=counts)


def unpack_split(source, scratch, vocab_size, *, ranking=False):
    files = {"baseline-vocab.txt", "binary-project-map.json"}
    for split in ("train", "val", "test"):
        files.update((f"baseline-{split}.jsonl", f"{split}-function-idx-mapping.pkl"))
        files.update(f"task2-{a}-{split}-functions.pkl" for a in ARCHS)
        if ranking and split != "test":
            files.update(f"task2-{a}-{split}-pairs.json" for a in ARCHS)
    with tarfile.open(source, "r:gz") as archive:
        if (sorted(archive.getnames()) != sorted("outputs/" + p for p in files)
                or not all(m.isfile() for m in archive)):
            raise ValueError("Unexpected Task 2 archive contents")
        archive.extractall(scratch, filter=_regular_member)
    vocab = scratch / "outputs/baseline-vocab.txt"
    tokens = vocab.read_text().splitlines()
    if len(tokens) != vocab_size or len(set(tokens)) != len(tokens):
        raise ValueError("Inconsistent combined vocabulary")
    return digest(vocab)


def stage_repaired(run, scratch):
    """Use a verified v3 split only. Old archives cannot initialize this experiment."""
    data = run / "data"
    with gzip.open(data / "manifest.json.gz", "rt") as f:
        manifest = json.load(f)
    source = data / "split.tar.gz"
    if (manifest["profile"] != "repaired" or manifest["encoded_overlap"] != 0
            or any(manifest["split"]["cross_split"].values())
            or manifest["split"]["n_rows"] != 400328
            or manifest["index_sha256"] != digest(run / "index.json.gz")
            or manifest["split_sha256"] != digest(source)):
        raise ValueError("Incompatible repaired split or failed leakage check")
    if unpack_split(source, scratch, manifest["vocab_size"], ranking=True) != manifest["vocab_sha256"]:
        raise ValueError("Repaired vocabulary mismatch")
    record = {k: manifest[k] for k in ("profile", "counts", "vocab_sha256", "vocab_size",
                                       "split_sha256", "index_sha256", "job")}
    record["pairs"] = {s: {a: manifest["checks"][s][a]["ranking"] for a in ARCHS}
                       for s in ("train", "val")}
    return record


def check_bert(folder, data):
    best = folder / "bert-best"
    config = json.loads((best / "config.json").read_text())
    done = json.loads((folder / "train-done.json").read_text())
    weights = best / "pytorch_model.bin"
    if (config["vocab_size"] != data["vocab_size"] or done["epochs"] != 10
            or not math.isfinite(done["best_loss"]) or not weights.stat().st_size):
        raise ValueError("Incomplete or incompatible BERT checkpoint")
    return digest(weights)


def run_stage(stage, run, scratch, data, bert_job):
    # paths.py reads BIAI_DATA_ROOT at import time.
    import pipeline

    if Path(pipeline.OUT) != scratch / "outputs":
        raise RuntimeError("Training output must be job-local")
    job = os.environ["SLURM_JOB_ID"]
    outputs = scratch / "outputs"
    bert = outputs / BERT_DIR
    cmd = ["uv", "run", "python", "-u"]
    if stage == "pretrain":
        if bert.exists() or (run / "pretrain.tar.gz").exists():
            raise FileExistsError("Fresh pretraining requires an unused run")
        pipeline.run_stage("pretrain", cmd + ["bert4_pretrain.py"], force=True)
        weights = check_bert(bert, data)
        meta = dict(data=data, bert_job=job, bert_sha256=weights)
        (bert / "run.json").write_text(json.dumps(meta, indent=2))
        save_archive(run / "pretrain.tar.gz", scratch, [bert])
        print(f"[combined] BERT saved in {run}, best SHA-256 {weights}", flush=True)
        return

    with tarfile.open(run / "pretrain.tar.gz", "r:gz") as archive:
        if any(Path(m.name).parts[:2] != ("outputs", BERT_DIR) for m in archive):
            raise ValueError("Unexpected file in pretrain archive")
        archive.extractall(scratch, filter=_regular_member)
    meta = json.loads((bert / "run.json").read_text())
    if (meta["data"] != data or meta["bert_job"] != bert_job
            or meta["bert_sha256"] != check_bert(bert, data)):
        raise ValueError("Wrong BERT run, dataset or vocabulary")
    print(f"[{stage}] BERT job {bert_job}, best SHA-256 {meta['bert_sha256']}", flush=True)

    name = f"task2-{stage}"
    task = outputs / "bert4-task2-hf"
    target = run / f"{name}.tar.gz"
    command = cmd + ["bert4_task2.py", "--shared-gpu", "--platform", stage]
    ranked = data.get("profile") == "repaired"
    training = command + (["--rank-weight", str(RANK_WEIGHT)] if ranked else [])
    pipeline.run_stage(name, training, force=True)
    done = json.loads((task / f"train-done-{stage}.json").read_text())
    if (not pipeline.stage_complete(name) or done["epochs"] != 15
            or not 0 <= done["best_acc"] <= 1):
        raise ValueError(f"Incomplete training for {stage}")
    if ranked:
        pairs = data["pairs"]
        if (done["rank_weight"] != RANK_WEIGHT or len(done["history"]) != done["epochs"]
                or any(r["train"]["ranked_pairs"] != pairs["train"][stage]["used_for_ranking"]
                       or r["val"]["pairs"] != pairs["val"][stage]["pairs"]
                       for r in done["history"])):
            raise ValueError("Ranking coverage differs from preflight")
        meta["rank_weight"] = RANK_WEIGHT
    meta.update(task2_job=job, platform=stage)
    (task / f"run-{stage}.json").write_text(json.dumps(meta, indent=2))
    # Keep the trained model even if the separate held-out evaluation fails.
    save_archive(target, scratch, [task])
    test_command = command + ["--eval"]
    details = outputs / "results" / f"{name}-details.json"
    if ranked:
        test_command.extend(["--test-details", str(details)])
    pipeline.run_eval(f"eval-{name}", name, test_command, force=True)
    result = Path(pipeline.result_path(name))
    accuracy = json.loads(result.read_text())["accuracy"]
    if not 0 <= accuracy <= 1:
        raise ValueError(f"Invalid test accuracy for {stage}")
    outputs_to_save = [task, result]
    if ranked:
        report = json.loads(details.read_text())
        if (report["n"] != data["counts"]["test"][stage] or
                round(report["accuracy"], 4) != accuracy):
            raise ValueError("Held-out evaluation coverage or accuracy mismatch")
        print(f"[{stage}] Test diagnostics: {report}", flush=True)
        outputs_to_save.append(details)
    save_archive(target, scratch, outputs_to_save)
    print(f"[{stage}] Saved model and test result to {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pretrain", *ARCHS))
    parser.add_argument("run", type=Path)
    parser.add_argument("bert_job", nargs="?")
    args = parser.parse_args()
    with job_storage() as (workspace, scratch):
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one Slurm GPU per worker")
        device = torch.cuda.get_device_properties(0)
        print(f"[{args.stage}] GPU {device.name}, UUID {device.uuid}", flush=True)
        root = workspace / "task2-v2"
        run = args.run.resolve(strict=True)
        if run.parent == workspace / "task2-v3/runs" and run.name.startswith("repaired-"):
            data = stage_repaired(run, scratch)
        elif run.parent == root / "runs" and run.name.startswith("combined-"):
            data = stage_split(root / "features", scratch)
        else:
            raise ValueError(f"Invalid run directory: {run}")
        print(f"[{args.stage}] {json.dumps(data, sort_keys=True)}", flush=True)
        run_stage(args.stage, run, scratch, data, args.bert_job)


if __name__ == "__main__":
    main()
