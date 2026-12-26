import json
from pathlib import Path
import pickle
import tempfile
import unittest

from task2_clean import ARCHS, SPLITS, build_train_vocab, filter_split, is_excluded


def key(name, arch="arm64", target="sigtool"):
    return name, "gcc", "7.0", "O2", arch, f"{arch}-gcc-7-O2_{target}"


class CleanSplitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "original"
        self.source.mkdir()
        self.out = self.source.parent / "clean"
        self.exclusions = {"x64": frozenset(), "arm64": frozenset(("shared",))}

    def make_source(self, leak=False):
        projects = {}
        for split in SPLITS:
            keys = [key(f"{split}A"), key(f"{split}B"), key(f"{split}C", "x64")]
            if split == "train":
                keys.insert(1, key("shared"))
            if split == "val" and leak:
                keys[0] = key("trainA")
            for k in keys:
                projects[k[5]] = "clamav"
            with (self.source / f"baseline-{split}.jsonl").open("w") as f:
                for k in keys:
                    row = dict(instruction_blocks=[k[0]], arch=k[4], opt=k[3])
                    f.write(json.dumps(row) + "\n")
            mapping = {k: i for i, k in reversed(list(enumerate(keys)))}
            (self.source / f"{split}-function-idx-mapping.pkl").write_bytes(pickle.dumps(mapping))
            for arch in ARCHS:
                path = self.source / f"task2-{arch}-{split}-functions.pkl"
                path.write_bytes(pickle.dumps([k for k in reversed(keys) if k[4] == arch]))
        (self.source / "binary-project-map.json").write_text(json.dumps(projects))
        (self.source / "baseline-vocab.txt").write_text("stale\n")

    def test_scoped_to_symbol_target_and_platform(self):
        self.assertTrue(is_excluded(key("shared"), self.exclusions))
        self.assertFalse(is_excluded(key("other"), self.exclusions))
        self.assertFalse(is_excluded(key("shared", "x64"), self.exclusions))
        self.assertFalse(is_excluded(key("shared", target="nmap"), self.exclusions))

    def test_only_train_tokens_and_both_orders_preserved(self):
        self.make_source()
        counts = filter_split(self.source, self.out, self.exclusions, workers=1)
        self.assertEqual(counts["train"]["arm64"]["removed_by_target"], {"sigtool": 1})
        self.assertEqual(counts["train"]["x64"]["removed"], 0)
        self.assertEqual((self.out / "baseline-vocab.txt").read_text().splitlines()[-3:],
                         ["trainA", "trainB", "trainC"])
        self.assertNotIn("shared", (self.out / "baseline-vocab.txt").read_text())
        self.assertNotIn("valA", (self.out / "baseline-vocab.txt").read_text())
        self.assertNotIn("testB", (self.out / "baseline-vocab.txt").read_text())
        self.assertEqual((self.source / "baseline-vocab.txt").read_text(), "stale\n")
        for split in SPLITS:
            mapping = pickle.loads((self.out / f"{split}-function-idx-mapping.pkl").read_bytes())
            keys = pickle.loads((self.out / f"task2-arm64-{split}-functions.pkl").read_bytes())
            self.assertEqual([mapping[k] for k in keys], [1, 0])
            rows = (self.out / f"baseline-{split}.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), len(mapping))
            for k, i in mapping.items():
                self.assertEqual(json.loads(rows[i])["instruction_blocks"], [k[0]])
        with self.assertRaises(FileExistsError):
            filter_split(self.source, self.out, self.exclusions)

    def test_reject_inconsistent_source_groups(self):
        self.make_source(leak=True)
        with self.assertRaisesRegex(ValueError, "spans splits"):
            filter_split(self.source, self.out, self.exclusions, workers=1)

    def test_parallel_vocab_chunk_boundary_inside_a_line(self):
        self.out.mkdir()
        with (self.out / "baseline-train.jsonl").open("w") as f:
            for block in ("one", "two", "three"):
                f.write(json.dumps(dict(instruction_blocks=[block], extra="x" * 600000)) + "\n")
        build_train_vocab(self.out, workers=2)
        self.assertEqual((self.out / "baseline-vocab.txt").read_text().splitlines()[-3:],
                         ["one", "two", "three"])
