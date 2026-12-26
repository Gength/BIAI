"""Synthetic, disk-free checks for the validation-only confusion diagnostic."""
from collections import Counter
import math
import unittest
from unittest.mock import patch

from task2_confusion import decision, input_signature, is_excluded, report, stage, stats


class ConfusionTests(unittest.TestCase):
    def test_partitioning_preserves_row_counts_and_recomputes_local_conflicts(self):
        examples = {
            # The first graph occurs under both labels across the full pool,
            # but only under O3 within the non-library subset.
            "a": ([0, 0, 2, 1], Counter({(2, True): 3, (3, False): 4})),
            "b": ([0, 0, 1, 2], Counter({(2, False): 1, (3, False): 2})),
            "c": ([1, 0, 0, 0], Counter({(0, False): 1, (1, False): 2})),
            "d": ([1, 0, 0, 0], Counter({(0, True): 1, (1, True): 1,
                                         (2, True): 1, (3, True): 1})),
        }
        out = report(examples, Counter({2: 5, 3: 4}))
        self.assertEqual(out["all"]["baseline"]["matrix"],
                         [[2, 0, 0, 0], [3, 0, 0, 0], [1, 0, 3, 1], [1, 0, 4, 2]])
        self.assertEqual(out["all"]["baseline"]["n"], 17)
        self.assertEqual(out["all"]["labels_23"], 12)
        self.assertEqual(out["all"]["mixed_labels_23"], 12)
        self.assertAlmostEqual(out["all"]["max_accuracy_23"], 7 / 12)
        self.assertEqual(out["other"]["mixed_labels_23"], 3)
        self.assertEqual(out["other"]["labels_23"], 7)
        self.assertEqual(out["other"]["remaining_inputs"]["matrix"][3][2], 4)
        self.assertEqual(out["shared"]["mixed_labels_23"], 2)
        self.assertEqual(out["shared"]["baseline"]["n"] + out["other"]["baseline"]["n"], 17)
        for r in out.values():
            self.assertEqual(r["mixed_inputs"]["n"] + r["remaining_inputs"]["n"], r["baseline"]["n"])

    def test_fixed_offset_only_reranks_o2_and_o3(self):
        self.assertEqual(decision([0, 0, 1, 1]), 2)
        self.assertEqual(decision([0, 0, 1, 1], 0.1), 3)
        self.assertEqual(decision([3, 0, 2, 1], 5), 0)
        self.assertEqual(decision([0, 4, 1, 3], 5), 1)
        self.assertEqual(decision([0, 0, 1, 1.01], -0.02), 2)

    def test_library_rule_matches_original_48_build_filter(self):
        core = {"x64": set(), "arm64": {"example"}}
        targets = {"libclamav.so.9.0.0", "sigtool", "freshclam"}
        for arch in core:
            for name in ("example", "other"):
                for opt in ("O0", "O1", "O2", "O3"):
                    for target in targets | {"unrelated"}:
                        key = (name, "gcc", "9.0", opt, arch, f"{arch}-gcc-9-{opt}_{target}")
                        self.assertEqual(is_excluded(key, core), target in targets and name in core[arch])

    def test_train_prior_uses_only_train_counts(self):
        samples = {"a": ([0, 0, 2, 1.8], Counter({(3, False): 100}))}
        out = report(samples, Counter({2: 4, 3: 2}))
        self.assertNotIn("shared", out)
        self.assertEqual(out["all"]["baseline"]["correct"], 0)
        self.assertEqual(out["all"]["train_prior"]["correct"], 100)
        self.assertAlmostEqual(out["all"]["train_prior"]["offset"], math.log(2))
        self.assertEqual(out["all"]["baseline"]["recall"], [None, None, None, 0.0])
        self.assertIsNone(stats([])["accuracy"])

    def test_staged_inputs_exclude_test_split(self):
        from pathlib import Path
        with patch("task2_confusion._extract") as extract:
            stage(Path("archives"), Path("temporary"))
        names = set().union(*(c.args[2] for c in extract.call_args_list))
        self.assertIn("outputs/baseline-val.jsonl", names)
        self.assertNotIn("outputs/baseline-train.jsonl", names)
        self.assertFalse(any("test" in n or "/results/" in n for n in names))

    def test_identity_uses_ordered_tokens_edges_and_weights(self):
        import torch
        ids = torch.tensor([[1, 2], [1, 3]])
        adj = torch.tensor([[0., 1.], [0., 0.]]).to_sparse().coalesce()
        key = input_signature(ids, adj)
        self.assertNotEqual(key, input_signature(ids.flip(0), adj))
        self.assertNotEqual(key, input_signature(ids, adj.transpose(0, 1).coalesce()))
        self.assertNotEqual(key, input_signature(ids, (adj * 2).coalesce()))
