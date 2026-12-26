"""Small CPU fixtures for the combined-data audit. No archived inputs."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import task2_gap
from task2_gap import RUN, TASK_JOB
from task2_gap_inputs import _windows, input_stats, pairs23
from task2_gap_libraries import build_key, constant_view
from task2_gap_overlap import classify, family
from task2_gap_operands import data_locations, kind
from task2_gap_metrics import (decompose, join, paired_change, ranking, same_cause,
                               test_detail as detail)


def row(name, label, sig, pred, gcc="7", target="curl"):
    scores = [float(i == pred) for i in range(4)]
    return dict(name=name, project="curl", target=target, gcc=gcc, arch="x64",
                binary=f"x64-gcc-{gcc}-O{label}_{target}", opt=f"O{label}", nodes=7,
                norm=sig, cfg="shared", text=sig, sig=sig, logits=scores, train_counts={},
                old_sig=sig, old_norm=sig, old_logits=scores, incomplete=0, size="06-09",
                raw_blocks=sig, decoded=sig)


class GapTests(unittest.TestCase):
    def test_library_matching_needs_all_sixteen_usable_builds(self):
        self.assertEqual(build_key("arm64-gcc-4.8-O2_libssl.so.3"),
                         ("arm64", "libssl.so.3", "4.8", "O2"))
        self.assertEqual(constant_view(["a"] * 16), "a")
        for case in (["a"] * 15, ["a"] * 15 + [None], ["a"] * 15 + ["b"]):
            self.assertIsNone(constant_view(case))

    def test_numeric_location_check_respects_offsets_and_section_limits(self):
        data = bytes(range(64))
        sec = [(".rodata", 8192, 8224, 8)]
        x = [(0, 5, "mov", "eax, 0x2008"), (5, 5, "mov", "eax, 0x2020")]
        self.assertEqual(data_locations(x, "x64", sec, data), {0: (".rodata", 8, data[16:32])})
        self.assertEqual(kind("arm64", "ldr", "x0, [x29, #16]"), "sp_or_fp_mem")
        self.assertEqual(kind("arm64", "add", "x0, x9, #12"), "add_nonstack")

    def test_adrp_def_does_not_survive_branch_or_register_write(self):
        page = [(0, 4, "adrp", "x9, #0x2000")] + [(4, 4, "nop", "")] * 8
        read = [(40, 4, "ldr", "x0, [x9, #8]")]
        sec = [(".rodata", 8192, 8224, 0)]
        def locate(extra):
            return data_locations(page + extra + read, "arm64", sec, bytes(range(32)))
        self.assertIn(9, locate([]))
        for barrier in [(36, 4, "b.ne", "#0"), (36, 4, "mov", "w9, w10"),
                        (36, 4, "ldp", "x1, x9, [sp]")]:
            self.assertFalse(locate([barrier]))

    def test_alternate_symbol_names_do_not_change_source_assignments(self):
        self.assertEqual(family("foo.isra.23.cold@0x4568"), "foo")
        self.assertEqual(family("foo.real"), "foo.real")
        r = row("foo", 2, "x", 3)
        categories = [("nmap", "foo", "other_project_same_name"),
                      ("curl", "foo@0x1234", "same_project_family"),
                      ("curl", "sub_eff0", "address_name"),
                      ("curl", "bar", "same_target_different_name")]
        for project, fn, tag in categories:
            self.assertEqual(classify(r, [(project, fn, "curl")]), tag)
        with self.assertRaisesRegex(ValueError, "Same project"):
            classify(r, [("curl", "foo", "curl")])

    def test_irreducible_errors_and_residual_are_disjoint(self):
        # First group is a 2:1 mixture, but the model predicts the minority.
        rows = [row("a", 2, "x", 3), row("b", 2, "x", 3),
                row("a", 3, "x", 3), row("c", 1, "y", 0), row("d", 0, "z", 0)]
        result = decompose(rows)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["ceiling"], 80.0)
        self.assertEqual(result["unavoidable"], 1)
        self.assertEqual(result["unavoidable23"], 1)
        self.assertEqual(result["excess"], 2)
        self.assertEqual(result["pure_misses"], 1)
        self.assertEqual(result["mixed_excess"], 1)
        self.assertEqual(result["collision23"], 3)
        self.assertEqual(input_stats(rows)["o23"]["upper"], 66.6667)
        self.assertEqual(detail(rows)["o23_causes"], {"unavailable": 1})
        rows[0]["logits"] = [0, 0, 1, 0]
        with self.assertRaisesRegex(ValueError, "identical graph"):
            decompose(rows)

    def test_pairing_holds_build_identity_fixed(self):
        rows = [row("f", 2, "one", 2), row("f", 3, "two", 3),
                row("f", 3, "one", 2, gcc="9"), row("f", 3, "one", 2, target="nmap")]
        self.assertEqual(list(pairs23(rows)), [(rows[0], rows[1])])
        data = input_stats(rows)
        self.assertEqual(data["pair_same_sig"], 0)
        self.assertEqual(data["pair_same_cfg"], 1)
        self.assertEqual(data["within_build"]["upper"], 100)
        self.assertEqual(data["sig"]["upper"], 75)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            list(pairs23(rows + [rows[0]]))

    def test_pair_ranking_separates_sign_and_order(self):
        a, b = row("g", 2, "x", 3), row("g", 3, "y", 3)
        b["logits"] = [0, 0, 0, 3]
        rank = ranking([(a, b)])
        self.assertEqual(rank["ordered_pct"], 100)
        self.assertEqual(rank["same_prediction"], 1)
        self.assertEqual(rank["both_correct"], 0)
        self.assertEqual(ranking([(a, a)])["ordered_pct"], 50)
        self.assertIsNone(ranking([])["ordered_pct"])

    def test_elf_cause_requires_both_observations(self):
        a = dict(sig="x", raw="1", pc="2", page="3", masked="4")
        b = a.copy()
        for key in ("raw", "pc", "page", "masked"):
            self.assertEqual(same_cause(a, b), key)
            b[key] = "different"
        self.assertEqual(same_cause(a, b), "remaining")
        self.assertEqual(same_cause(a, dict(b, pc=None)), "incomplete")
        self.assertEqual(same_cause(a, dict(b, raw=None)), "unavailable")
        self.assertEqual(same_cause(a, dict(b, sig="y")), "distinct_input")

    def test_rejoin_checks_new_and_legacy_inputs(self):
        rows = [row("a", 2, "x", 3), row("a", 3, "y", 2)]
        base = dict(run=RUN, data={"vocab_size": 1717}, splits={"test": rows})
        pred = dict(run=RUN, task2=TASK_JOB, data=base["data"], split="test",
                    rows=copy.deepcopy(rows[::-1]))
        self.assertEqual(join(base, pred, "test"), rows)
        pred["rows"][0]["old_sig"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Signature"):
            join(base, pred, "test")
        with self.assertRaisesRegex(ValueError, "Different dataset"):
            join(base, pred, "val")

    def test_bootstrap_clusters_versions_and_levels(self):
        rows = [row("a", 2, "x", 3), row("a", 3, "y", 3, gcc="9")]
        rows[0]["old_logits"] = [0, 0, 1, 0]
        stat = paired_change(rows, "old_logits", "logits", repeats=16)
        self.assertEqual(stat["groups"], 1)
        self.assertEqual(stat["lost"], 1)
        self.assertEqual(stat["ci95_pp"], [-50, -50])

    def test_shard_offsets_preserve_first_and_last_records(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rows"
            p.write_bytes(b"abc\na\nlast")
            self.assertEqual(list(_windows(p, 2)), [(p, 0, 0, 2), (p, 2, 6, 1)])

    def test_validation_does_not_change_frozen_model_or_test_path(self):
        import torch
        from models.model import CFGFusionModel
        from models.tokenizer import AsmTokenizer

        class Encoder(torch.nn.Module):
            config = SimpleNamespace(pad_token_id=0)

            def encode_block_embeddings(self, input_ids, **kwargs):
                return input_ids[:, :8].float()

        key = ("x64", "fixture")
        graph = dict(instruction_blocks=["push rax", "ret"] * 3,
                     adjacency_matrix=dict(shape=[6, 6], row=[0, 1], col=[1, 2], data=[1, 1]))
        dataset = SimpleNamespace(tokenizer=AsmTokenizer(corpus=graph["instruction_blocks"]),
                                  seq_len=16)
        model = CFGFusionModel(Encoder(), d_model=8).eval()
        head = torch.nn.Linear(64, 4).eval()
        original = copy.deepcopy(model.state_dict())
        probe = copy.deepcopy(model.order_cnn)
        for layer in probe.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.running_mean = layer.running_var = None
        with patch.dict(vars(task2_gap), _GRAPHS={key: graph}, _MODELS={"x64": (model, head)},
                        _DATASET=dataset, _PROBES={}, _GC=None):
            _, baseline = task2_gap._forward(key)
            task2_gap._PROBES = {"x64": probe}
            _, val = task2_gap._forward(key)
        self.assertNotIn("graph_stats", baseline)
        self.assertEqual(len(val.pop("graph_stats")), 4)
        self.assertEqual(val, baseline)
        for k, v in model.state_dict().items():
            torch.testing.assert_close(v, original[k], rtol=0, atol=0)
        self.assertFalse(model.fusion._forward_pre_hooks)

    def test_graph_classification_uses_platform_columns_and_checks_both_encoders(self):
        import torch
        from models.graph_dataset import _encode_blocks
        from models.tokenizer import AsmTokenizer

        blocks = ["ldr x0, [sp+<STACK:P16>]", "add w0, w1, <CONST:P1> " * 40]
        tok = AsmTokenizer(corpus=blocks)
        ds = SimpleNamespace(tokenizer=tok, seq_len=128)
        ids = _encode_blocks(tok, blocks, 128)
        encoder = SimpleNamespace(encode_block_embeddings=lambda *args, **kw: None,
                                  gc_head=lambda _: torch.arange(16.).view(2, 8))
        arm = task2_gap.gc_validation(encoder, ds, "arm64", blocks, ids)
        self.assertEqual(arm, dict(gc=[5, 7, 9, 11], encoder_mismatches=0))
        ids[0, 0] = 9
        x64 = task2_gap.gc_validation(encoder, ds, "x64", blocks, ids)
        self.assertEqual(x64, dict(gc=[4, 6, 8, 10], encoder_mismatches=1))


if __name__ == "__main__":
    unittest.main()
