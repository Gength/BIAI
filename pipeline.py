#!/usr/bin/env python
"""One-command reproduction pipeline.

Runs the whole Order-Matters flow:
    normalize -> split -> pretrain -> Task1 finetune (O2/O3) + full-pool eval
                                       -> Task2 train (x64/arm64) + eval

Idempotent: a stage is skipped iff its artifact exists AND is newer than the
pre-trained checkpoint (so re-running after a pretrain re-run re-does every
downstream stage automatically). Failed stages exit non-zero and can be
resumed by re-running this script.  When a previous run was interrupted after
source changes, use ``--resume`` to trust the completed-stage markers from
that run and continue at the first incomplete stage.

Usage:
    sbatch train.sh                           # job-local storage and compressed archives
    uv run python pipeline.py                 # run everything (resumable)
    uv run python pipeline.py --resume        # continue an interrupted run
    uv run python pipeline.py --force pretrain  # force one stage
"""
import argparse
import glob
import json
import os

import re
import subprocess
import sys
import time
from paths import BASELINE_DIR, OUTPUT_DIR


ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = OUTPUT_DIR
LOG_DIR = os.environ.get("BIAI_LOG_DIR", os.path.join(ROOT, "logs"))
RESULT_DIR = os.path.join(OUT, "results")

PRETRAIN_MARK = os.path.join(OUT, "bert4-pretrain-hf", "bert-best", "pytorch_model.bin")
FT_O2 = os.path.join(OUT, "bert4-finetune-hf-o2", "CFGFusion-best.pth")
FT_O3 = os.path.join(OUT, "bert4-finetune-hf-o3", "CFGFusion-best.pth")
T2_X64 = os.path.join(OUT, "bert4-task2-hf", "CFGFusion-task2-x64-best.pth")
T2_ARM64 = os.path.join(OUT, "bert4-task2-hf", "CFGFusion-task2-arm64-best.pth")

FINETUNE_EPOCHS = 8    # explicit reproduction setting; paper does not publish epochs


def log_path(name):
    return os.path.join(LOG_DIR, f"{name}.log")


def result_path(name):
    return os.path.join(RESULT_DIR, f"{name}.json")


def _newer_than_all(path, dependencies):
    """Return whether an artifact exists and is newer than every dependency."""
    if not path or not os.path.exists(path):
        return False
    if any(not os.path.exists(dep) for dep in dependencies):
        return False
    return os.path.getmtime(path) > max(os.path.getmtime(dep)
                                        for dep in dependencies)


def _completed_after(artifact, marker, dependencies):
    """Require both a fresh artifact and a fresh completion marker."""
    return (_newer_than_all(artifact, dependencies)
            and _newer_than_all(marker, dependencies))


def _result_complete(result_name, expected):
    """Return whether a metric result is structurally usable.

    Result files do not have a separate completion marker, so validate the
    small JSON payload when ``--resume`` asks us to trust a prior run.
    """
    try:
        with open(result_path(result_name), encoding="utf-8") as f:
            value = json.load(f)
    except (OSError, ValueError, TypeError):
        return False
    return expected.issubset(value) and all(
        isinstance(value[key], (int, float)) for key in expected)


def stage_complete(name):
    """Check completion without consulting current source/data mtimes.

    This is deliberately weaker than :func:`stage_ready`.  It is used only by
    the explicit ``--resume`` recovery mode, where the user is asserting that
    the existing artifacts belong to the interrupted experiment.  A missing
    training marker means that a timeout/kill interrupted that stage, even if
    a best-so-far weight file exists.
    """
    if name == "normalize":
        baseline_files = glob.glob(os.path.join(BASELINE_DIR, "*.pkl"))
        return (len(baseline_files) >= 1000
                and os.path.exists(os.path.join(BASELINE_DIR,
                                                "normalize-done.json")))
    if name == "split":
        required = [
            "baseline-vocab.txt", "binary-project-map.json",
            "baseline-train.jsonl", "baseline-val.jsonl",
            "baseline-test.jsonl", "train-function-idx-mapping.pkl",
            "val-function-idx-mapping.pkl", "test-function-idx-mapping.pkl",
        ]
        required += [
            f"task1-{opt}-{split}-function_pool.csv"
            for opt in ("o2", "o3")
            for split in ("train", "val", "test")
        ]
        required += [
            f"task2-{arch}-{split}-functions.pkl"
            for arch in ("x64", "arm64")
            for split in ("train", "val", "test")
        ]
        return all(os.path.exists(os.path.join(OUT, path)) for path in required)
    if name == "pretrain":
        return (os.path.exists(PRETRAIN_MARK)
                and os.path.exists(os.path.join(
                    OUT, "bert4-pretrain-hf", "train-done.json")))
    if name == "finetune-o2":
        return _checkpoint_and_marker_complete(
            FT_O2, os.path.join(OUT, "bert4-finetune-hf-o2",
                                "train-done.json"))
    if name == "finetune-o3":
        return _checkpoint_and_marker_complete(
            FT_O3, os.path.join(OUT, "bert4-finetune-hf-o3",
                                "train-done.json"))
    if name == "task2-x64":
        return _checkpoint_and_marker_complete(
            T2_X64, os.path.join(OUT, "bert4-task2-hf",
                                 "train-done-x64.json"))
    if name == "task2-arm64":
        return _checkpoint_and_marker_complete(
            T2_ARM64, os.path.join(OUT, "bert4-task2-hf",
                                   "train-done-arm64.json"))
    if name == "eval-o2":
        return _result_complete("task1-o2", {"mrr10", "rank1"})
    if name == "eval-o3":
        return _result_complete("task1-o3", {"mrr10", "rank1"})
    if name == "eval-task2-x64":
        return _result_complete("task2-x64", {"accuracy"})
    if name == "eval-task2-arm64":
        return _result_complete("task2-arm64", {"accuracy"})
    raise KeyError(f"unknown pipeline stage: {name}")


def _checkpoint_and_marker_complete(checkpoint, marker):
    """A training stage is complete only after its marker was written."""
    return os.path.exists(checkpoint) and os.path.exists(marker)


def stage_ready(name):
    """Artifact check per stage (None = not runnable yet, see stages below)."""
    # The precomputed baseline is mounted outside the code checkout. Its marker
    # is input provenance, so source-code mtime must not trigger re-extraction.
    baseline_files = glob.glob(os.path.join(BASELINE_DIR, "*.pkl"))
    normalize_ready = (
        len(baseline_files) >= 1000
        and os.path.exists(os.path.join(BASELINE_DIR, "normalize-done.json"))
    )
    split_marker = os.path.join(OUT, "baseline-vocab.txt")
    split_dependencies = [os.path.join(ROOT, "split_dataset.py")]
    if baseline_files:
        split_dependencies.append(max(
            baseline_files, key=os.path.getmtime))
    split_ready = (_newer_than_all(split_marker, split_dependencies)
                   and stage_complete("split"))
    def model_sources(*names):
        return [os.path.join(ROOT, "models", name) for name in names]

    # Dependency sets are intentionally stage-specific.  In particular,
    # changes to graph fusion/retrieval must not invalidate a completed
    # multi-hour BERT pretraining run which never imports those modules.
    pretrain_sources = model_sources(
        "bert.py", "checkpoint_utils.py", "collatefn.py", "dataset.py",
        "tokenizer.py", "trainer.py")
    graph_sources = model_sources(
        "batch_sampler.py", "bert.py", "checkpoint_utils.py", "collatefn.py",
        "dataset.py", "graph_dataset.py", "model.py",
        "retrieval.py", "tokenizer.py", "trainer.py")
    task2_sources = model_sources(
        "batch_sampler.py", "bert.py", "checkpoint_utils.py", "dataset.py",
        "graph_dataset.py", "model.py", "tokenizer.py", "trainer.py")
    pretrain_dependencies = pretrain_sources + [
        os.path.join(ROOT, "bert4_pretrain.py"),
        split_marker,
        os.path.join(OUT, "baseline-train.jsonl"),
        os.path.join(OUT, "baseline-val.jsonl"),
    ]
    pretrain_done = os.path.join(OUT, "bert4-pretrain-hf", "train-done.json")
    pretrain_ready = _completed_after(
        PRETRAIN_MARK, pretrain_done, pretrain_dependencies)

    finetune_dependencies = graph_sources + [
        os.path.join(ROOT, "bert4_finetune.py"), PRETRAIN_MARK]
    task2_dependencies = task2_sources + [
        os.path.join(ROOT, "bert4_task2.py"), PRETRAIN_MARK]
    eval_dependencies = graph_sources + [
        os.path.join(ROOT, "bert_caculate_similarity.py")]
    checks = {
        "normalize": normalize_ready,
        "split": split_ready,
        "pretrain": pretrain_ready,
        "finetune-o2": _completed_after(
            FT_O2, os.path.join(OUT, "bert4-finetune-hf-o2", "train-done.json"),
            finetune_dependencies),
        "finetune-o3": _completed_after(
            FT_O3, os.path.join(OUT, "bert4-finetune-hf-o3", "train-done.json"),
            finetune_dependencies),
        "eval-o2": _newer_than_all(
            result_path("task1-o2"), eval_dependencies + [FT_O2]),
        "eval-o3": _newer_than_all(
            result_path("task1-o3"), eval_dependencies + [FT_O3]),
        "task2-x64": _completed_after(
            T2_X64, os.path.join(OUT, "bert4-task2-hf", "train-done-x64.json"),
            task2_dependencies),
        "task2-arm64": _completed_after(
            T2_ARM64, os.path.join(OUT, "bert4-task2-hf", "train-done-arm64.json"),
            task2_dependencies),
        "eval-task2-x64": _newer_than_all(
            result_path("task2-x64"), task2_dependencies + [T2_X64]),
        "eval-task2-arm64": _newer_than_all(
            result_path("task2-arm64"), task2_dependencies + [T2_ARM64]),
    }
    return checks[name]


def run_stage(name, cmd, force=False, resume=False, archives=None):
    if not force:
        if stage_ready(name):
            print(f"[pipeline] skip {name} (artifact up to date)")
            return False
        if resume and stage_complete(name):
            print(f"[pipeline] skip {name} (resume: completed marker)")
            return False
    if archives and name in ("normalize", "split"):
        archives.prepare_inputs()
    os.makedirs(LOG_DIR, exist_ok=True)
    print(f"[pipeline] === {name} ===", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    # HF emits one longest-first truncation warning per sequence pair with the
    # slow tokenizer (9.1M lines / 2.1GB in the last pretraining run).  The
    # message is informational and the configured truncation is intentional.
    env.setdefault("TRANSFORMERS_VERBOSITY", "error")
    with open(log_path(name), "w") as f:
        proc = subprocess.run(
            cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
    dt = (time.time() - t0) / 60
    if proc.returncode != 0:
        print(f"[pipeline] FAILED {name} after {dt:.1f} min — see {log_path(name)}")
        sys.exit(1)
    print(f"[pipeline] done {name} ({dt:.1f} min)", flush=True)
    return True


def run_eval(name, result_name, cmd, force=False, resume=False):
    if not force:
        if stage_ready(name):
            print(f"[pipeline] skip {name} (artifact up to date)")
            return False
        if resume and stage_complete(name):
            print(f"[pipeline] skip {name} (resume: completed result)")
            return False
    os.makedirs(RESULT_DIR, exist_ok=True)
    print(f"[pipeline] === {name} ===", flush=True)
    env = os.environ.copy()
    env.setdefault("TRANSFORMERS_VERBOSITY", "error")
    proc = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    text = proc.stdout + proc.stderr
    if proc.returncode != 0:
        with open(log_path(name), "w") as f:
            f.write(text)
        print(f"[pipeline] FAILED {name} — see {log_path(name)}")
        sys.exit(1)
    metrics = {}
    for pat, key in [
        (r"MRR10:\s*([\d.]+)", "mrr10"),
        (r"Rank1:\s*([\d.]+)", "rank1"),
        (r"[Aa]ccuracy(?:\s*[:(]\s*|\s+)([\d.]+)", "accuracy"),
    ]:
        m = re.search(pat, text)
        if m:
            metrics[key] = float(m.group(1))
    expected = ({"mrr10", "rank1"} if result_name.startswith("task1-")
                else {"accuracy"})
    if not expected.issubset(metrics):
        with open(log_path(name), "w") as f:
            f.write(text)
        missing = ", ".join(sorted(expected - metrics.keys()))
        print(f"[pipeline] FAILED {name}: missing metrics {missing} — "
              f"see {log_path(name)}")
        sys.exit(1)
    with open(result_path(result_name), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[pipeline] {name}: {metrics}", flush=True)
    return True


def main(archives=None):
    parser = argparse.ArgumentParser(description="One-command reproduction pipeline")
    parser.add_argument("--until", choices=("split", "pretrain", "eval-o3"),
                        help="stop after this stage and its archive for the next Slurm job")
    parser.add_argument("--force", default=None,
                        help="force a single stage to re-run (e.g. pretrain)")
    parser.add_argument(
        "--resume", action="store_true",
        help=("continue an interrupted experiment from completed-stage "
              "markers, ignoring current mtime freshness for stages before "
              "the first stage that must run"),
    )
    args = parser.parse_args()

    if archives:
        archives.restore()

    if args.resume:
        print("[pipeline] recovery mode: trusting completed-stage markers",
              flush=True)

    stages = [
        ("normalize", ["uv", "run", "python", "normalize_instr.py", "--force"]),
        ("split", ["uv", "run", "python", "split_dataset.py"]),
        ("pretrain", ["uv", "run", "python", "bert4_pretrain.py"]),
        ("finetune-o2", ["uv", "run", "python", "bert4_finetune.py",
                         "--task1_opt", "o2", "--epochs", str(FINETUNE_EPOCHS)]),
        ("eval-o2", None),  # filled below
        ("finetune-o3", ["uv", "run", "python", "bert4_finetune.py",
                         "--task1_opt", "o3", "--epochs", str(FINETUNE_EPOCHS)]),
        ("eval-o3", None),
        ("task2-x64", ["uv", "run", "python", "bert4_task2.py", "--platform", "x64"]),
        ("eval-task2-x64", None),
        ("task2-arm64", ["uv", "run", "python", "bert4_task2.py", "--platform", "arm64"]),
        ("eval-task2-arm64", None),
    ]

    def eval_cmd(opt, checkpoint):
        return ["uv", "run", "python", "bert_caculate_similarity.py",
                "--checkpoint", checkpoint,
                "--pretrained", os.path.join(OUT, "bert4-pretrain-hf", "bert-best"),
                "--pool", os.path.join(OUT, f"task1-{opt}-test-function_pool.csv"),
                "--device", "cuda"]

    eval_cmds = {
        "eval-o2": ("task1-o2", eval_cmd("o2", FT_O2)),
        "eval-o3": ("task1-o3", eval_cmd("o3", FT_O3)),
        "eval-task2-x64": (
            "task2-x64", ["uv", "run", "python", "bert4_task2.py",
                           "--platform", "x64", "--eval"]),
        "eval-task2-arm64": (
            "task2-arm64", ["uv", "run", "python", "bert4_task2.py",
                             "--platform", "arm64", "--eval"]),
    }

    # In recovery mode, stale-but-complete stages before the first incomplete
    # stage are trusted.  Once a stage actually runs, normal dependency/mtime
    # invalidation resumes for all downstream stages so a regenerated upstream
    # artifact cannot silently coexist with an old downstream model.
    recovery_open = bool(args.resume)
    for name, cmd in stages:
        force = (args.force == name)
        if name in eval_cmds:
            result_name, eval_command = eval_cmds[name]
            ran = run_eval(name, result_name, eval_command, force=force,
                           resume=recovery_open)
        elif cmd is not None:
            ran = run_stage(name, cmd, force=force, resume=recovery_open,
                            archives=archives)
        else:
            continue
        if ran:
            if archives:
                if not stage_complete(name):
                    raise RuntimeError(f"Incomplete stage {name}, keeping prior archive")
                archives.save(name)
            recovery_open = False
        if args.until == name:
            print(f"[pipeline] completed through {name}", flush=True)
            return

    # Summary
    print("\n[pipeline] ================= SUMMARY =================")
    for name in ["task1-o2", "task1-o3", "task2-x64", "task2-arm64"]:
        path = result_path(name)
        if os.path.exists(path):
            print(f"[pipeline] {name}: {json.load(open(path))}")
    print("[pipeline] all stages done — update RESULTS.md with the numbers above")


if __name__ == "__main__":
    main()
