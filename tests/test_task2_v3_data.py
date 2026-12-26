import unittest
from unittest.mock import patch

from task2_v3_data import excluded, cross_split_links, make_pairs
from task2_v3_index import without_vocab


def item(name, opt, sig, eligible=True, target="bin", arch="x64", gcc="7.0"):
    return dict(name=name, opt=opt, encoded=sig, eligible=eligible,
                target=target, arch=arch, gcc=gcc, project="curl")


class RepairedDataTests(unittest.TestCase):
    def test_final_test_matrix_needs_no_pair_labels(self):
        import torch
        import bert4_task2 as task
        from types import SimpleNamespace

        class Scores(torch.nn.Module):
            def forward(self, ids, adjacency):
                return torch.cat(ids)

        labels = torch.tensor([0, 1, 2, 2, 3])
        ids = list(torch.eye(4)[[0, 1, 3, 2, 2]].split(1))
        loader = [(ids, [None] * 5, labels)]
        cfg = SimpleNamespace(rank_weight=0.2, use_amp=False, node_budget=2)
        details = {}
        with patch.object(task, "make_progress", side_effect=lambda it, desc: it):
            _, acc = task.run_epoch(Scores(), torch.nn.Identity(), loader, torch.device("cpu"),
                                    False, cfg, phase="test", diagnostics=details)
        self.assertEqual(acc, 3/5)
        self.assertEqual((details["n"], details["correct"]), (5, 3))
        self.assertEqual(details["recall"], {"O0": 1.0, "O1": 1.0, "O2": 0.5, "O3": 0.0})
        self.assertEqual(details["matrix"][2:], [[0, 0, 1, 1], [0, 0, 1, 0]])

    def test_exact_scope_of_the_library_filter(self):
        target = "libclamav.so.9.0.0"
        symbols = {("arm64", target, "f")}
        key = ("f", "gcc", "9.0", "O2", "arm64", "arm64-gcc-9-O2_" + target)
        self.assertTrue(excluded(key, "clamav", symbols))
        self.assertFalse(excluded(key, "openssl", symbols))
        self.assertFalse(excluded(key[:-1] + ("arm64-gcc-9-O2_libssl.so.3",), "clamav", symbols))
        self.assertFalse(excluded(key[:4] + ("x64", "x64-gcc-9-O2_" + target), "clamav", symbols))

    def test_train_only_vocab_collision_links(self):
        rows = [item("a", "O0", "same"), item("b", "O1", "same"),
                item("c", "O2", "same", arch="arm64")]
        self.assertEqual(cross_split_links(rows, ["val", "test", "train"]), [(0, 1)])
        self.assertEqual(cross_split_links(rows, ["val", "val", "test"]), [])

    def test_only_exact_symbol_distinct_input_pairs_in_platform_order(self):
        rows = [item("foo", "O3", "a"), item("alias", "O2", "a"),
                item("foo", "O2", "b"), item("foo", "O2", "c", target="different"),
                item("alias", "O3", "b", False), item("dup", "O2", "a"),
                item("dup", "O3", "a"), item("foo", "O3", "c", gcc="9.0")]
        pairs, counts = make_pairs(rows)
        self.assertEqual(pairs, [[2, 0]])
        self.assertEqual(counts, {"matched": 3, "ambiguous_symbol": 1, "identical": 1, "pairs": 1})
        self.assertEqual(len(rows), 8)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            make_pairs(rows+[rows[0]])

    def test_vocabulary_free_keys_respect_sequence_limit_and_edges(self):
        def signature(word, edge=1):
            row = dict(instruction_blocks=[word, "ret"], adjacency_matrix={
                "row": [0], "col": [edge], "shape": [2, 2], "data": [1]})
            return without_vocab(row, str.split)
        prefix = "mov " * 126
        self.assertEqual(signature(prefix + "rax"), signature(prefix + "rbx"))
        self.assertNotEqual(signature("mov rax"), signature("mov rbx"))
        self.assertNotEqual(signature("mov"), signature("mov", 0))
