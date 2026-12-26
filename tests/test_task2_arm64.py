"""Use real ARM64 instruction details without reading the training archives."""
import unittest

import capstone
from angr.block import CapstoneInsn

from models.tokenizer import AsmTokenizer
from task2_arm64 import normalize_arm64


class Arm64NormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder = capstone.Cs(capstone.CS_ARCH_ARM64, capstone.CS_MODE_LITTLE_ENDIAN)
        cls.decoder.detail = True

    def decode(self, raw, address=0):
        insn, = self.decoder.disasm(bytes.fromhex(raw), address)
        return insn

    def test_indexed_memory_preserves_extend_and_shift_in_both_wrappers(self):
        for raw, expected in {
            "206862f8": "ldr x0, [x1+x2]",
            "207862f8": "ldr x0, [x1+x2+lsl+<IMM>]",
            "204862f8": "ldr x0, [x1+w2+uxtw]",
            "205862f8": "ldr x0, [x1+w2+uxtw+<IMM>]",
            "20d862f8": "ldr x0, [x1+w2+sxtw+<IMM>]",
            "20e862f8": "ldr x0, [x1+x2+sxtx]",
            "20786238": "ldrb w0, [x1+x2+lsl+<IMM>]",  # explicit LSL #0
        }.items():
            with self.subTest(raw=raw):
                insn = self.decode(raw)
                self.assertEqual(normalize_arm64(insn), expected)
                self.assertEqual(normalize_arm64(CapstoneInsn(insn)), expected)

    def test_writeback_survives_real_tokenization_and_encoding(self):
        examples = ["200840f9", "200c41f8", "200441f8", "207862f8", "205862f8", "20d862f8"]
        lines = [normalize_arm64(self.decode(raw)) for raw in examples]
        tokenizer = AsmTokenizer(corpus=lines)
        self.assertIn("<PREINDEX>", tokenizer._tokenize(lines[1]))
        self.assertIn("<POSTINDEX>", tokenizer._tokenize(lines[2]))
        self.assertEqual(tokenizer._tokenize(lines[4]),
                         ["ldr", "x0", ",", "[", "x1", "+", "w2", "+", "uxtw", "+", "<IMM>", "]"])
        ids = {tuple(tokenizer.encode_block(line)["input_ids"]) for line in lines}
        self.assertEqual(len(ids), len(lines))
        self.assertFalse(any(tokenizer.unk_token_id in seq for seq in ids))

    def test_immediate_callback_is_typed_and_uses_capstone_operand_positions(self):
        for raw, expected in {
            "ff8300d1": [(2, 32, "imm")],    # sub sp, sp, #32
            "fd7bbfa9": [(2, -16, "disp")],  # stp x29, x30, [sp, #-16]!
            "fd7bc1a8": [(3, 16, "disp")],   # ldp x29, x30, [sp], #16
            "200440f8": [(2, 0, "disp")],    # ldr x0, [x1], #0
            "200c40f8": [(1, 0, "disp")],    # ldr x0, [x1, #0]!
            "207862f8": [(1, 3, "shift")],   # ldr x0, [x1, x2, lsl #3]
            "20c8228b": [(2, 2, "shift")],   # add x0, x1, w2, sxtw #2
            "20044091": [(2, 1, "imm"), (2, 12, "shift")],
        }.items():
            with self.subTest(raw=raw):
                calls = []
                original = self.decode(raw)

                def render(insn, index, value, kind):
                    self.assertIs(insn, original)
                    calls.append((index, value, kind))
                    return "<NUM>"

                line = normalize_arm64(original, format_immediate=render)
                self.assertEqual(calls, expected)
                self.assertEqual(line.count("<NUM>"), len(expected))

    def test_branch_and_literal_addresses_bypass_numeric_features(self):
        def unexpected(*args):
            self.fail("address was passed to the numeric formatter")

        for raw, expected in {
            "04000014": "b <TARGET>",
            "04000094": "bl <TARGET>",
            "40000054": "b.eq <TARGET>",
            "400000b4": "cbz x0, <TARGET>",
            "80001836": "tbz w0, <IMM>, <TARGET>",
            "40000010": "adr x0, <IMM>",
            "40000090": "adrp x0, <IMM>",
            "20020058": "ldr x0, <IMM>",
            "20020098": "ldrsw x0, <IMM>",
            "200200d8": "prfm <IMM>",
        }.items():
            with self.subTest(raw=raw):
                for address in (0, 0x401000):
                    self.assertEqual(normalize_arm64(self.decode(raw, address),
                                                     format_immediate=unexpected), expected)

    def test_other_common_operands(self):
        for raw, expected in {
            "c0035fd6": "ret",
            "ff830091": "add sp, sp, <IMM>",
            "200840f9": "ldr x0, [x1+<IMM>]",
            "20005ff8": "ldur x0, [x1+<IMM>]",
            "2070c24c": "ld1 v0, [x1] <POSTINDEX>, x2",
            "2008028b": "add x0, x1, x2, lsl <IMM>",
        }.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_arm64(self.decode(raw)), expected)
