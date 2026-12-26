import json
from pathlib import Path
import pickle
import tempfile
import unittest

import capstone

from models.tokenizer import AsmTokenizer
from normalize_instr import normalize_instruction_assembly_code
from task2_immediates import render_variants
from task2_variants import VARIANTS, decode_block, merge_split


def decoder(arch):
    cs = (capstone.Cs(capstone.CS_ARCH_ARM64, 0) if arch == "arm64"
          else capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64))
    cs.detail = True
    return cs


def variants(arch, raw, address=0):
    insn, = decoder(arch).disasm(bytes.fromhex(raw), address)
    try:
        original = normalize_instruction_assembly_code(insn, 64)
    except AttributeError as exc:
        if arch != "arm64" or "scale" not in str(exc):
            raise
        original = "invalid"
    return render_variants(insn, arch, original)


class Task2NumericTests(unittest.TestCase):
    def test_numeric_scope_and_token_ids(self):
        examples = [
            ("x64", "4883ec20", "<STACK:P32>"),
            ("x64", "488b4424f8", "<STACK:N8>"),
            ("x64", "48c1e003", "<SHIFT:P3>"),
            ("x64", "4883f805", "<CONST:P5>"),
            ("arm64", "ff8300d1", "<STACK:P32>"),
            ("arm64", "fd7bbfa9", "<STACK:N16>"),
            ("arm64", "fd7bc1a8", "<STACK:P16>"),
            ("arm64", "1f0800f1", "<CONST:P2>"),
        ]
        tokenizer = AsmTokenizer()
        for arch, raw, marker in examples:
            with self.subTest(raw=raw):
                address, numbers, both = variants(arch, raw)
                self.assertNotIn(marker, address)
                self.assertIn(marker, tokenizer._tokenize(numbers))
                self.assertIn(marker, tokenizer._tokenize(both))
                tokenizer.build_vocab([both])
                ids = tokenizer.encode_block(both)["input_ids"]
                self.assertIn(tokenizer.vocab[marker], ids)

    def test_non_stack_and_large_numbers_and_addresses_remain_hidden(self):
        for arch, raw in [("x64", "e801000000"), ("x64", "488d0501000000"),
                          ("x64", "488b4008"), ("x64", "4881ec00200000"),
                          ("x64", "4883f820"), ("arm64", "40000090"),
                          ("arm64", "40000010"), ("arm64", "20020058"),
                          ("arm64", "00800091"), ("arm64", "04000094"),
                          ("arm64", "80001836"), ("arm64", "200840f9")]:
            with self.subTest(raw=raw):
                result = variants(arch, raw)
                self.assertEqual(result, variants(arch, raw, 0x401000))
                for text in result:
                    self.assertNotRegex(text, "<(STACK|SHIFT|CONST):")

    def test_arm_addressing_and_immediate_controls_are_separable(self):
        addr, num, both = variants("arm64", "207862f8")
        self.assertEqual(num, "invalid")
        self.assertEqual(addr, "ldr x0, [x1+x2+lsl+<IMM>]")
        self.assertEqual(both, "ldr x0, [x1+x2+lsl+<SHIFT:P3>]")
        addr, num, both = variants("arm64", "fd7bbfa9")
        self.assertIn("<PREINDEX>", addr)
        self.assertNotIn("<PREINDEX>", num)
        self.assertIn("<PREINDEX>", both)

    def test_block_replay_rejects_misalignment_even_when_cached(self):
        class Memory:
            def load(self, addr, length):
                return bytes.fromhex("4883ec20 4883c420")
        cs, cache = decoder("x64"), {}
        self.assertEqual(decode_block("x64", 0, [], Memory(), cs, cache), ("", "", ""))
        row = decode_block("x64", 0, ["sub rsp, <IMM>"], Memory(), cs, cache)
        self.assertEqual(row[-1], "sub rsp, <STACK:P32>")
        with self.assertRaisesRegex(ValueError, "disagree"):
            decode_block("x64", 0, ["add rsp, <IMM>"], Memory(), cs, cache)
        with self.assertRaises(ValueError):
            decode_block("x64", 0, ["sub rsp, <IMM>", "add rsp, <IMM>", "ret"],
                         Memory(), cs, cache)

    def test_merge_keeps_cfg_and_refuses_unmatched_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (*VARIANTS, "clean", "shards"):
                (root / name).mkdir()
            key = ("f", "gcc", "7.0", "O2", "arm64", "binary")
            source = root / "clean"
            (source / "val-function-idx-mapping.pkl").write_bytes(pickle.dumps({key: 0}))
            row = {"instruction_blocks": ["old"], "arch": "arm64", "opt": "O2",
                   "adjacency_matrix": {"shape": [1, 1], "row": [0], "col": [0], "data": [1]}}
            (source / "baseline-val.jsonl").write_text(json.dumps(row) + "\n")
            shard = root / "shards" / "binary"
            shard.write_bytes(pickle.dumps({"f": [["old"], ["a"], ["n"], ["b"]]}))
            task = ("val", source, root, root / "shards")
            merge_split(task)
            for profile, text in zip(VARIANTS, "anb"):
                path = root / profile / "baseline-val.jsonl"
                self.assertEqual(json.loads(path.read_text()), dict(row, instruction_blocks=[text]))
                path.unlink()
            shard.write_bytes(pickle.dumps({"f": [["other"], ["a"], ["n"], ["b"]]}))
            with self.assertRaisesRegex(ValueError, "Misaligned"):
                merge_split(task)
