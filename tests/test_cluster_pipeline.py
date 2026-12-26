"""Use small temporary fixtures to exercise the cluster archive workflow."""
import hashlib
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

from cluster_pipeline import StageArchives, extract_inputs, main
import pipeline


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Path(temp.name) / "workspace"
        self.scratch = Path(temp.name) / "node"
        self.store = StageArchives(self.workspace, self.scratch)
        self.store.source.parent.mkdir(parents=True)

    def make_zip(self, names):
        path = self.store.source
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for name in names:
                z.writestr("Dataset-1/" + name, b"\x7fELFtest")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_suffix(".zip.sha256").write_text(f"{digest}  {path.name}\n")
        return path

    def test_selective_input_and_checksum(self):
        names = ["curl/x64-gcc-7-O2_curl", "openssl/arm64-gcc-9-Os_libssl"]
        source = self.make_zip(names + ["z3/arm64-gcc-7-O2_z3", "curl/x64-clang-7-O2_curl",
                                        "curl/mips64-gcc-7-O2_curl", "curl/foreign.pkl"])
        self.assertEqual(extract_inputs(source, self.scratch), 2)
        files = [str(p.relative_to(self.scratch)) for p in self.scratch.rglob("*")
                 if p.is_file()]
        self.assertCountEqual(files, names)
        self.assertFalse((source.parent / "Dataset-1").exists())
        source.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            extract_inputs(source, self.scratch / "retry")
        self.assertFalse((self.scratch / "retry").exists())

    def test_reject_unsafe_paths(self):
        source = self.make_zip(["../x64-gcc-7-O2_escape"])
        with self.assertRaises(ValueError):
            extract_inputs(source, self.scratch)
        self.store.archives.mkdir()
        with tarfile.open(self.store.archives / "split.tar.gz", "w:gz") as archive:
            archive.addfile(tarfile.TarInfo("../escape"))
        with self.assertRaises(tarfile.FilterError):
            self.store.restore()
        self.assertFalse((self.scratch.parent / "escape").exists())

    def test_restore_completed_stages_without_inputs_or_caches(self):
        expected = ["baseline/output_example.pkl", "baseline/normalize-done.json",
                    "outputs/baseline-train.jsonl", "outputs/baseline-vocab.txt",
                    "outputs/bert4-pretrain-hf/bert-best/config.json",
                    "outputs/bert4-pretrain-hf/train-done.json",
                    "outputs/results/task1-o2.json"]
        for i, name in enumerate(expected + ["outputs/cache/state", "data/Dataset-1/raw",
                                              "outputs/.split-shards-test/tmp"]):
            path = self.scratch / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
            os.utime(path, (1700000000 + i, 1700000000 + i))
        for stage in ("normalize", "split", "pretrain", "eval-o2"):
            self.store.save(stage)
        self.assertCountEqual([p.name for p in self.store.archives.iterdir()],
                              ["baseline.tar.gz", "split.tar.gz", "training.tar.gz"])
        # A failed replacement must leave the previous checkpoint and metrics intact.
        with patch.object(tarfile.TarFile, "add", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.store.save("finetune-o2")
        restored = self.scratch.parent / "other-node"
        StageArchives(self.workspace, restored).restore()
        self.assertCountEqual([str(p.relative_to(restored)) for p in restored.rglob("*")
                               if p.is_file()], expected)
        for i, name in enumerate(expected):
            self.assertEqual((restored / name).read_text(), name)
            self.assertEqual((restored / name).stat().st_mtime, 1700000000 + i)

    def test_reject_login_or_workspace_tmpdir(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(SystemExit, "sbatch"):
                main()
            os.environ.update(SLURM_JOB_ID="1", TMPDIR=str(self.workspace),
                              BIAI_DATA_ROOT=str(self.workspace))
            with self.assertRaisesRegex(SystemExit, "TMPDIR"):
                main()

    def test_pipeline_publishes_only_completed_stages(self):
        store = Mock()
        with (patch("sys.argv", ["cluster_pipeline.py"]),
              patch.object(pipeline, "run_stage", return_value=True),
              patch.object(pipeline, "stage_complete", side_effect=[True, False])):
            with self.assertRaisesRegex(RuntimeError, "Incomplete stage split"):
                pipeline.main(archives=store)
        store.restore.assert_called_once_with()
        store.save.assert_called_once_with("normalize")

    def test_skipped_stage_does_not_extract_raw_data(self):
        store = Mock()
        with patch.object(pipeline, "stage_ready", return_value=True):
            self.assertFalse(pipeline.run_stage("normalize", [], archives=store))
            self.assertFalse(pipeline.run_stage("split", [], archives=store))
        store.prepare_inputs.assert_not_called()

    def test_slurm_jobs_publish_each_stage_once_in_order(self):
        complete = []
        store = Mock()
        store.save.side_effect = complete.append

        def needs_run(name, *args, **kwargs):
            return name not in complete

        jobs = [
            (["--until", "split"], ["normalize", "split"]),
            (["--until", "split"], []),
            (["--until", "pretrain"], ["pretrain"]),
            (["--until", "eval-o3"],
             ["finetune-o2", "eval-o2", "finetune-o3", "eval-o3"]),
            ([], ["task2-x64", "eval-task2-x64", "task2-arm64", "eval-task2-arm64"]),
        ]
        with (patch.object(pipeline, "run_stage", side_effect=needs_run),
              patch.object(pipeline, "run_eval", side_effect=needs_run),
              patch.object(pipeline, "stage_complete", return_value=True),
              patch.object(pipeline, "RESULT_DIR", str(self.scratch))):
            for args, expected in jobs:
                before = len(complete)
                with patch("sys.argv", ["cluster_pipeline.py", *args]):
                    pipeline.main(archives=store)
                self.assertEqual(complete[before:], expected)
        self.assertEqual(store.restore.call_count, len(jobs))
