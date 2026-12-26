"""Combined pretraining, one GPU shared by both platforms, separate outputs."""
import gzip
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import pipeline
from cluster_pipeline import save_archive
from train_task2_combined import ARCHS, BERT_DIR, digest, run_stage, stage_split


class SharedGpuTests(unittest.TestCase):
    def test_one_visible_gpu_and_limited_microbatches(self):
        import torch
        from bert4_task2 import Config, _pack_by_node_budget, configure_shared_gpu

        config = Config()
        gpu = torch.device("cuda")
        # Exercise the real allocator's device-index validation on a CPU host.
        with (patch.object(torch.cuda, "device_count", return_value=1),
              patch.object(torch.cuda, "get_device_properties") as props,
              patch.object(torch.cuda.memory, "_lazy_init"),
              patch.object(torch._C, "_cuda_setMemoryFraction", create=True) as limit):
            props.return_value.uuid = "fixture"
            configure_shared_gpu(config, gpu)
            limit.assert_called_once_with(0.45, 0)
            props.assert_called_once_with(0)
        self.assertEqual(config.batch_size, 10)
        self.assertEqual(config.node_budget, 1536)
        shapes = [1000, 536, 1000, 1000, 800, 700, 500, 300, 30, 2]
        groups = _pack_by_node_budget([torch.empty((n, 1)) for n in shapes],
                                     [None] * 10, torch.arange(10), config.node_budget)
        self.assertTrue(all(sum(len(x) for x in ids) <= 1536 for ids, _, _ in groups))
        self.assertEqual([len(x) for ids, _, _ in groups for x in ids], shapes)
        self.assertEqual([int(y) for _, _, labels in groups for y in labels], list(range(10)))

    def test_reject_multiple_gpus(self):
        import torch
        from bert4_task2 import Config, configure_shared_gpu

        with patch.object(torch.cuda, "device_count", return_value=2):
            with self.assertRaisesRegex(RuntimeError, "exactly one"):
                configure_shared_gpu(Config(), torch.device("cuda"))


class CombinedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.run = base / "run"
        self.run.mkdir()
        self.input = base / "features"
        (self.input / "combined").mkdir(parents=True)
        self.source = self.input / "combined/split.tar.gz"
        out = base / "build/outputs"
        out.mkdir(parents=True)
        (out / "baseline-vocab.txt").write_text("<PAD>\n<CLS>\n")
        (out / "binary-project-map.json").write_text("{}")
        counts = {}
        for split in ("train", "val", "test"):
            counts[split] = {arch: 1 for arch in ARCHS}
            (out / f"baseline-{split}.jsonl").touch()
            (out / f"{split}-function-idx-mapping.pkl").touch()
            for arch in ARCHS:
                (out / f"task2-{arch}-{split}-functions.pkl").touch()
        save_archive(self.source, out.parent, out.iterdir())
        with gzip.open(self.input / "validation.json.gz", "wt") as stream:
            json.dump(dict(profiles={"combined": dict(sha256=digest(self.source), vocab=2)},
                           splits=counts), stream)
        self.local = base / "compute"
        self.local.mkdir()
        self.out = self.local / "outputs"
        self.logs = base / "logs"
        self.enterContext(patch.multiple(pipeline, OUT=str(self.out), LOG_DIR=str(self.logs),
                                        RESULT_DIR=str(self.out / "results")))
        self.enterContext(patch.dict(os.environ, SLURM_JOB_ID="123"))

    def test_bad_hash_before_extraction(self):
        self.source.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            stage_split(self.input, self.local)
        self.assertFalse(self.out.exists())

    def seed_bert(self):
        data = stage_split(self.input, self.local)
        def make_bert(name, command, force):
            self.assertEqual((name, command[-1], force), ("pretrain", "bert4_pretrain.py", True))
            best = self.out / BERT_DIR / "bert-best"
            best.mkdir(parents=True)
            (best / "config.json").write_text('{"vocab_size":2}')
            (best / "pytorch_model.bin").write_bytes(b"test")
            (best.parent / "train-done.json").write_text('{"epochs":10,"best_loss":0.5}')
        with patch.object(pipeline, "run_stage", side_effect=make_bert):
            run_stage("pretrain", self.run, self.local, data, None)
        (self.out / BERT_DIR).rename(self.local / "initial")
        return data

    def test_reject_old_bert_and_mismatched_metadata(self):
        data = self.seed_bert()
        with patch.object(pipeline, "run_stage") as train:
            with self.assertRaises(FileExistsError):
                run_stage("pretrain", self.run, self.local, data, None)
            for meta, job in [(data, "124"), (dict(data, vocab_sha256="changed"), "123")]:
                with self.assertRaisesRegex(ValueError, "Wrong BERT"):
                    run_stage("x64", self.run, self.local, meta, job)
            train.assert_not_called()

    def test_independent_archives_with_same_bert(self):
        data = self.seed_bert()
        for arch in ARCHS:
            name = f"task2-{arch}"
            folder = self.out / "bert4-task2-hf"
            checkpoint = folder / f"CFGFusion-{name}-best.pth"
            def train(stage, command, force):
                self.assertIn("--shared-gpu", command)
                self.assertEqual((stage, command[-2:], force), (name, ["--platform", arch], True))
                folder.mkdir()
                checkpoint.write_bytes(b"test")
                (folder / f"train-done-{arch}.json").write_text('{"epochs":15,"best_acc":0.8}')
            def evaluate(stage, result, command, force):
                self.assertIn("--shared-gpu", command)
                self.assertEqual(command[-3:], ["--platform", arch, "--eval"])
                self.assertTrue((self.run / f"{name}.tar.gz").exists())
                path = Path(pipeline.result_path(result))
                path.parent.mkdir(exist_ok=True)
                path.write_text('{"accuracy":0.75}')
            with (patch.object(pipeline, "run_stage", side_effect=train),
                  patch.object(pipeline, "run_eval", side_effect=evaluate),
                  patch.object(pipeline, f"T2_{arch.upper()}", str(checkpoint))):
                run_stage(arch, self.run, self.local, data, "123")
            folder.rename(self.local / arch)
        for arch in ARCHS:
            with tarfile.open(self.run / f"task2-{arch}.tar.gz") as tar:
                self.assertIn(f"outputs/results/task2-{arch}.json", tar.getnames())
                self.assertFalse(any(BERT_DIR in n or "baseline-" in n for n in tar.getnames()))
                meta = json.load(tar.extractfile(f"outputs/bert4-task2-hf/run-{arch}.json"))
                self.assertEqual((meta["bert_job"], meta["data"], meta["platform"]),
                                 ("123", data, arch))
