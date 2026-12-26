"""Synthetic leakage checks for the third Task 2 split."""
from collections import Counter
import json
import random
import unittest

from task2_v3_split import split_rows


def sample(name, sig, *, project="p", arch="x64", opt="O0", target="lib", gcc="7"):
    return dict(name=name, sig=sig, project=project, arch=arch, opt=opt,
                target=target, gcc=gcc, binary=f"{arch}-gcc-{gcc}-{opt}_{target}")


class SplitTests(unittest.TestCase):
    def test_stratified_coverage_and_serializable_counts(self):
        rows = [sample(f"f{i}", f"{p}-{i}-{o}", project=p, arch=a, opt=o)
                for p in ("curl", "nmap") for i in range(20)
                for a in ("arm64", "x64") for o in ("O0", "O1", "O2", "O3")]
        assignments, stats = split_rows(rows)
        self.assertEqual(len(assignments), len(rows))
        self.assertEqual(stats["raw_groups"], 40)
        self.assertEqual(stats["components"], 40)
        self.assertEqual(sum(stats["cross_split"].values()), 0)
        self.assertEqual(stats, json.loads(json.dumps(stats, allow_nan=False)))
        for split, expected in (("train", 256), ("val", 32), ("test", 32)):
            counts = stats["splits"][split]
            self.assertEqual(assignments.count(split), expected)
            self.assertEqual(counts["n"], expected)
            self.assertEqual(list(counts["by_arch"].values()), [expected // 2] * 2)
            self.assertEqual(list(counts["by_project"].values()), [expected // 2] * 2)
            self.assertEqual(list(counts["by_opt"].values()), [expected // 4] * 4)
            self.assertEqual(counts["by_arch_opt"]["arm64"]["O3"], expected // 8)
            self.assertEqual(counts["by_arch_project"]["x64"]["curl"], expected // 4)
        for i in range(0, len(rows), 8):
            self.assertEqual(len(set(assignments[i:i+8])), 1)

    def test_family_and_cross_project_signature_join_transitively(self):
        rows = [sample("func", "a"),
                sample("func.isra.7.constprop.1.cold@0xFA", "b", arch="arm64", gcc="9"),
                sample("func.part.3", "c", target="another", opt="O2"),
                sample("different", "c", project="q"),
                sample("different.clone.1", "d", project="q", gcc="4.8"),
                sample("third", "d", project="r", opt="O3"),
                sample("third", "z", project="r", arch="arm64", opt="O1"),
                sample("func", "e", project="s"), sample("func.real", "c", arch="arm64")]
        assignments, stats = split_rows(rows)
        self.assertEqual(len(set(assignments[:7])), 1)
        self.assertEqual(len(set(assignments)), 3)
        self.assertEqual(stats["raw_groups"], 8)
        self.assertEqual(stats["families"], 5)
        self.assertEqual(stats["signatures"], 7)
        self.assertEqual(stats["components"], 3)
        self.assertEqual(stats["largest_component"], 7)

    def test_anonymous_symbols_keep_address_and_scope_signatures_by_arch(self):
        rows = [sample("sub_1000", "one"), sample("sub_2000", "two"),
                sample("sub_3000", "one", arch="arm64"), sample("sub_4000", "one")]
        assignments, stats = split_rows(rows)
        self.assertEqual(stats["families"], 4)
        self.assertEqual(len(set(assignments[:3])), 3)
        self.assertEqual(assignments[0], assignments[3])

    def test_extra_links_merge_oov_collisions_and_do_not_mutate_input(self):
        rows = [sample(str(i), str(i)) for i in range(8)]
        original = [dict(r) for r in rows]
        links = [(0, 3), (3, 5), (5, 6), (0, 0), (3, 5)]
        assignments, stats = split_rows(rows, extra_links=iter(links))
        self.assertEqual(rows, original)
        self.assertEqual(stats["extra_links"], len(links))
        self.assertEqual(stats["components"], 5)
        self.assertEqual(stats["largest_component"], 4)
        for a, b in links:
            self.assertEqual(assignments[a], assignments[b])
        self.assertEqual(split_rows(rows, extra_links=reversed(links))[0], assignments)

    def test_reproducibility_independent_of_input_order_and_global_rng(self):
        rows = [sample(f"f{i}", str(i // 2), project=str(i % 3), opt=f"O{i % 4}")
                for i in range(100)]
        state = random.getstate()
        expected, stats = split_rows(rows)
        self.assertEqual(state, random.getstate())
        indices = list(range(len(rows)))
        random.Random(871).shuffle(indices)
        permuted, other = split_rows([rows[i] for i in indices], seed=42)
        self.assertEqual(permuted, [expected[i] for i in indices])
        self.assertEqual(stats, other)
        self.assertNotEqual(split_rows(rows, seed=43)[0], expected)

    def test_large_group_is_indivisible_and_small_groups_balance_rows(self):
        for shared, expected in ((75, [80, 10, 10]), (90, [90, 5, 5])):
            rows = [sample(str(i), "common" if i < shared else str(i)) for i in range(100)]
            assignments, stats = split_rows(rows)
            self.assertEqual(assignments[:shared], ["train"] * shared)
            self.assertEqual(stats["largest_component"], shared)
            self.assertEqual(sorted(Counter(assignments).values(), reverse=True), expected)

    def test_invalid_links_missing_signatures_and_impossible_splits(self):
        rows = [sample(str(i), str(i)) for i in range(4)]
        for link in ((0, -1), (0, 4), (0, "1"), (1, True)):
            with self.assertRaisesRegex(ValueError, "index"):
                split_rows(rows, extra_links=[link])
        for sig in ("", None):
            with self.assertRaisesRegex(ValueError, "signature"):
                split_rows(rows + [sample("bad", sig)])
        for data in ([], rows[:2], [sample("a", "x")] * 5):
            with self.assertRaisesRegex(ValueError, "three independent"):
                split_rows(data)
