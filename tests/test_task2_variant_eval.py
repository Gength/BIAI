import json
from pathlib import Path
import pickle
import tempfile
import unittest

from models.tokenizer import AsmTokenizer
from task2_variant_eval import evaluate_variant


def graph(arch, opt, blocks, edges=()):
    return dict(arch=arch, opt=opt, instruction_blocks=blocks,
                adjacency_matrix=dict(row=[u for u, _ in edges], col=[v for _, v in edges],
                                      data=[1] * len(edges), shape=[len(blocks)] * 2))


class VariantEvalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        tokenizer = AsmTokenizer(corpus=["mov add ret"])
        tokenizer.save_vocab(str(self.root / "baseline-vocab.txt"))

    def write_split(self, rows):
        # Reverse insertion order so only the stored index controls the join.
        index = {(f"function{i}", "gcc", "9", r["opt"], r["arch"], "sample"): i
                 for i, r in reversed(list(enumerate(rows)))}
        (self.root / "val-function-idx-mapping.pkl").write_bytes(pickle.dumps(index))
        (self.root / "baseline-val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_subset_conflicts_respect_platform_and_coalesced_edges(self):
        blocks = ["mov", "ret"]
        rows = [graph("x64", opt, blocks, [(0, 1), (1, 0)])
                for opt in ("O0", "O2", "O2")]
        rows += [graph("x64", "O3", blocks, [(1, 0), (0, 1)]),
                 graph("x64", "O3", blocks, [(0, 1)]),
                 graph("arm64", "O2", blocks, [(0, 1)])]
        self.write_split(rows)
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        result = evaluate_variant(self.root)
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, before)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        x = result["x64"]
        self.assertEqual((x["n"], x["distinct"], x["conflicts"], x["correct"], x["upper"]),
                         (5, 2, 4, 3, 60.0))
        self.assertEqual((x["o23_n"], x["o23_distinct"], x["o23_groups"],
                          x["o2_conflicts"], x["o3_conflicts"], x["o23_conflicts"],
                          x["o23_correct"], x["o23_upper"]), (4, 2, 1, 2, 1, 3, 3, 75.0))
        self.assertEqual((x["blocks"], x["tokens"]), (10, 10))
        self.assertEqual(result["arm64"]["conflicts"], 0)

    def test_unknowns_and_truncation_are_counted_per_instance(self):
        first = "mov " * 125 + "unseen"
        second = "mov " * 125 + "other unseen_tail"
        self.write_split([graph("arm64", "O2", [first]), graph("arm64", "O3", [second]),
                          graph("arm64", "O3", [second]), graph("x64", "O1", ["ret"])])
        result = evaluate_variant(str(self.root))
        a = result["arm64"]
        self.assertEqual((a["n"], a["distinct"], a["o23_conflicts"]), (3, 1, 3))
        self.assertEqual((a["blocks"], a["truncated_blocks"], a["truncated_pct"]),
                         (3, 2, 66.6667))
        self.assertEqual((a["tokens"], a["oov_tokens"]), (380, 5))
        self.assertEqual((a["retained_tokens"], a["retained_oov_tokens"]), (378, 3))
        self.assertEqual(a["o23_upper"], 66.6667)
        self.assertEqual(result["x64"]["o23_n"], 0)
        self.assertIsNone(result["x64"]["o23_upper"])

    def test_label_mismatch_or_missing_index_row_fails(self):
        self.write_split([graph("arm64", "O2", ["mov"])])
        val = self.root / "baseline-val.jsonl"
        val.write_text(val.read_text().replace("O2", "O3"))
        with self.assertRaisesRegex(ValueError, "label"):
            evaluate_variant(self.root)
        val.write_text("")
        with self.assertRaises(ValueError):
            evaluate_variant(self.root)

    def test_vocabulary_cannot_silently_fall_back_to_defaults(self):
        self.write_split([graph("arm64", "O2", ["mov"])])
        (self.root / "baseline-vocab.txt").unlink()
        with self.assertRaises(FileNotFoundError):
            evaluate_variant(self.root)
