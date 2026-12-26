"""Small CPU checks of Task 2 pairing, one-step gradients and held-out reporting."""
import copy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import mock_open, patch

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import bert4_task2 as task
from models.task2_ranking import (
    IndexedGraphs, PairedBatchSampler, load_pairs, rank_loss_sum, validation_metrics,
)


class RankingInputTests(unittest.TestCase):
    def setUp(self):
        self.keys = [
            ("func", "gcc", "7.0", "O2", "x64", "x64-gcc-7-O2_bin_name"),
            ("func", "gcc", "7.0", "O3", "x64", "x64-gcc-7-O3_bin_name"),
        ]

    def read(self, pairs):
        with patch("builtins.open", mock_open(read_data=json.dumps(pairs))):
            return load_pairs("pairs.json", self.keys, "x64")

    def test_validate_order_disjointness_and_indices(self):
        self.assertEqual(self.read([[0, 1]]), [(0, 1)])
        for rows in ({}, [0, 1], [[0]], [[0, 0]], [[1, 0]], [[0, 1], [0, 1]],
                     [[-1, 0]], [[0, 2]], [[False, 1]], [[0, 1.0]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.read(rows)

    def test_validate_compiler_function_architecture_and_target(self):
        before = self.keys[1]
        for col, value in [(0, "another"), (1, "clang"), (2, "9.0"), (3, "O1"),
                           (4, "arm64"), (5, "x64-gcc-7-O3_other_bin")]:
            self.keys[1] = before[:col] + (value,) + before[col+1:]
            with self.subTest(column=col), self.assertRaises(ValueError):
                self.read([[0, 1]])

    def test_reject_invalid_coefficient_before_loading_data(self):
        for weight in ("nan", "-0.1", "inf"):
            with (self.subTest(weight=weight),
                  patch("sys.argv", ["task2", "--rank-weight", weight]),
                  patch("sys.stderr"), self.assertRaises(SystemExit)):
                task.main()


class RankingSamplerTests(unittest.TestCase):
    def test_all_pair_counts_and_tails(self):
        for n in range(32):
            shapes = [(i % 5) + 1 for i in range(n)]
            for p in range(n // 2 + 1):
                pairs = [(2*i, 2*i+1) for i in range(p)]
                s = PairedBatchSampler(shapes, shapes, pairs, 10, 10, 42)
                batches = list(s)
                self.assertEqual(len(batches), len(s))
                self.assertEqual(sorted(sum(batches, [])), list(range(n)))
                found = []
                for i, batch in enumerate(batches):
                    self.assertEqual(len(batch), min(n - i*10, 10))
                    for j in range(s.pair_count(batch)):
                        found.append(tuple(batch[2*j:2*j+2]))
                self.assertCountEqual(found, pairs)

    def test_shuffle_reproducibility_and_over_budget_pairs(self):
        shapes = [1000, 537, 1000, 536] + [10] * 50
        s = PairedBatchSampler(shapes, shapes, [(0, 1), (2, 3)], 10, 1536, 42)
        self.assertEqual(s.skipped, 1)
        self.assertEqual(s.pairs, [(2, 3)])
        first = list(s)
        self.assertEqual(first, list(s))
        self.assertEqual(sorted(sum(first, [])), list(range(len(shapes))))
        self.assertEqual(sum(s.pair_count(b) for b in first), 1)
        s.set_epoch(1)
        self.assertNotEqual(first, list(s))
        with self.assertRaisesRegex(ValueError, "split"):
            s.pair_count([2, 0])

    def test_pair_never_straddles_memory_groups(self):
        shapes = [800, 400, 200, 400, 500, 300, 240]
        ids = [torch.empty(n, 1) for n in shapes]
        groups = task._pack_by_node_budget(ids, [None] * 7, torch.arange(7), 1536, 2)
        self.assertEqual([[int(y) for y in labels] for _, _, labels in groups],
                         [[0, 1], [2, 3, 4, 5], [6]])
        with self.assertRaisesRegex(ValueError, "budget"):
            task._pack_by_node_budget(ids, [None] * 7, torch.arange(7), 1100, 2)


class _Features(nn.Module):
    def forward(self, ids, adj):
        return torch.stack([x[0].float() for x in ids])


class RankingLossTests(unittest.TestCase):
    def setUp(self):
        self.pairs = [(0, 1), (2, 3), (4, 5)]
        self.shapes = [2, 1, 1, 2, 2, 2, 2, 2, 1, 2]
        self.labels = torch.tensor([2, 3, 2, 3, 2, 3, 0, 1, 0, 2])
        self.features = torch.tensor([[i / 9, (i % 3) - 1] for i in range(10)])
        graphs = [(self.features[i].repeat(n, 1), torch.eye(n), self.labels[i])
                  for i, n in enumerate(self.shapes)]
        self.ds = IndexedGraphs(graphs)
        self.device = torch.device("cpu")

    def test_order_and_unpaired_gradients(self):
        logits = torch.tensor([[0, 0, 2, 1], [0, 0, 1, 2], [0, 0, 2, 4]],
                              dtype=torch.float32, requires_grad=True)
        loss = rank_loss_sum(logits, 1)
        self.assertLess(loss, rank_loss_sum(logits.flip(0), 1))
        loss.backward()
        self.assertGreater(logits.grad[0, 3], 0)
        self.assertLess(logits.grad[1, 3], 0)
        self.assertEqual(logits.grad[2].abs().sum(), 0)
        self.assertEqual(logits.grad[:, :2].abs().sum(), 0)

    def test_one_logical_update_independent_of_memory_groups(self):
        initial = nn.Linear(2, 4)
        ref = copy.deepcopy(initial)
        opt = torch.optim.SGD(ref.parameters(), lr=0.07)
        logits = ref(self.features)
        ce = F.cross_entropy(logits, self.labels)
        diffs = logits[:, 3] - logits[:, 2]
        ranking = torch.stack([F.softplus(diffs[i] - diffs[j]) for i, j in self.pairs]).mean()
        objective = ce + 0.2 * ranking
        objective.backward()
        opt.step()
        for budget in (4, 6, 100):
            sampler = PairedBatchSampler(self.shapes, self.shapes, self.pairs, 10, budget, 42)
            loader = DataLoader(self.ds, batch_sampler=sampler, collate_fn=task.collate_indexed)
            head = copy.deepcopy(initial)
            opt = torch.optim.SGD(head.parameters(), lr=0.07)
            config = SimpleNamespace(rank_weight=0.2, use_amp=False, node_budget=budget)
            stats = {}
            with (patch.object(task, "make_progress", side_effect=lambda it, desc: it),
                  patch.object(opt, "step", wraps=opt.step) as step):
                loss, _ = task.run_epoch(_Features(), head, loader, self.device, True,
                                         config, opt, diagnostics=stats)
                self.assertEqual(step.call_count, 1)
            self.assertAlmostEqual(loss, objective.item(), places=6)
            self.assertEqual(stats["ranked_pairs"], 3)
            self.assertAlmostEqual(stats["ce"], ce.item(), places=6)
            self.assertAlmostEqual(stats["pair_loss"], ranking.item(), places=6)
            for x, y in zip(head.parameters(), ref.parameters()):
                torch.testing.assert_close(x, y)

    def test_validation_uses_ce_and_all_pairs_across_batches(self):
        config = SimpleNamespace(use_amp=False, rank_weight=0.2, node_budget=2)
        head = nn.Linear(2, 4)
        indices = [1, 5, 6, 4, 7, 9, 8, 2, 0, 3]
        loader = DataLoader(self.ds, batch_sampler=[indices[:4], indices[4:]],
                            collate_fn=task.collate_indexed)
        expected = head(self.features).detach()
        metrics = {}
        with patch.object(task, "make_progress", side_effect=lambda it, desc: it):
            loss, acc = task.run_epoch(_Features(), head, loader, self.device, False, config,
                                       val_pairs=self.pairs, diagnostics=metrics)
        self.assertAlmostEqual(loss, F.cross_entropy(expected, self.labels).item(), places=6)
        self.assertAlmostEqual(acc, (expected.argmax(1) == self.labels).float().mean().item())
        self.assertEqual(metrics, validation_metrics(expected, self.labels, list(range(10)),
                                                     self.pairs))
        # Test scoring has no pair sidecar, even if --rank-weight is present.
        plain = DataLoader(self.ds.graphs, batch_size=10, collate_fn=task.collate)
        with patch.object(task, "make_progress", side_effect=lambda it, desc: it):
            test_loss, test_acc = task.run_epoch(_Features(), head, plain, self.device, False,
                                                 config, phase="test")
        self.assertAlmostEqual(test_loss, loss, places=6)
        self.assertEqual(test_acc, acc)

    def test_ties_get_half_credit_for_ranking_only(self):
        logits = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 2, 0], [0, 0, 0, 2]])
        labels = torch.tensor([2, 3, 2, 3])
        stats = validation_metrics(logits, labels, [0, 1, 2, 3], [(0, 1), (2, 3)])
        self.assertEqual(stats["order_accuracy"], 0.75)
        self.assertEqual(stats["both_correct_rate"], 0.5)
        self.assertEqual(stats["recall"], {"O0": None, "O1": None, "O2": 0.5, "O3": 0.5})
        with self.assertRaisesRegex(ValueError, "indices"):
            validation_metrics(logits, labels, [0, 0, 2, 3], [])


if __name__ == "__main__":
    unittest.main()
