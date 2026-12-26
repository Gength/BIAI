"""Small synthetic checks for the read-only Task 2 diagnostics."""
from types import SimpleNamespace
import unittest

import capstone

from audit_task2 import audit_function, graph_key, json_graph_key, mask_pc, only_nops
from task2_linkage import address_views, compare_symbols, numeric_controls
from task2_report import ceiling, compare_levels


def arm_record(hex_bytes):
    def legacy_indexed_operand(instruction, bits):
        # Replay the archived failure without requiring the production
        # normalizer to keep failing if its operand handling later changes.
        return str(instruction.operands[-1].mem.scale)

    data = bytes.fromhex(hex_bytes)
    cs = capstone.Cs(capstone.CS_ARCH_ARM64, capstone.CS_MODE_LITTLE_ENDIAN)
    cs.detail = True
    address, bias = 0x401000, 0x400000
    block = SimpleNamespace(addr=address, size=len(data), bytes=data,
                            capstone=SimpleNamespace(insns=list(cs.disasm(data, address))))
    func = SimpleNamespace(addr=address, name="example")
    elf = SimpleNamespace(function=lambda start: data if start == 0x1000 else None,
                          read=lambda start, size: data[:size] if start == 0x1000 else None,
                          names={0x1000: {"example"}}, occurrences={"example": 1})
    cfg = SimpleNamespace(model=SimpleNamespace(get_any_node=lambda _: None))
    return audit_function("arm64", func, 0, cfg, elf, bias, legacy_indexed_operand, cs, [block])


class Task2AuditTests(unittest.TestCase):
    def test_indexed_arm_loads_decode_before_legacy_normalization_fails(self):
        basic = arm_record("206862f8")    # ldr x0, [x1, x2]
        shifted = arm_record("207862f8")  # ldr x0, [x1, x2, lsl #3]
        self.assertTrue(basic["unique_symbol"])
        self.assertEqual(basic["stats"]["decoded_bytes"], 4)
        self.assertEqual(basic["stats"]["incomplete_blocks"], 0)
        self.assertEqual(basic["stats"]["scale_errors"], 1)
        self.assertEqual(basic["norm"], graph_key(["invalid"], []))
        self.assertEqual(basic["norm"], shifted["norm"])
        self.assertNotEqual(basic["repair"], shifted["repair"])

    def test_branch_mask_does_not_remove_test_bit_or_register(self):
        self.assertEqual(mask_pc("arm64", "tbz", "w1, #3, #0x80"), "w1, #3, <REL>")
        self.assertEqual(mask_pc("x64", "call", "rax"), "rax")
        self.assertEqual(mask_pc("x64", "mov", "eax, [rip - 0x55]"), "eax, [rip + <REL>]")
        self.assertEqual(mask_pc("arm64", "ldr", "x1, [x0, #8]"), "x1, [x0, #8]")

    def test_padding_requires_complete_decoding(self):
        decoder = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
        self.assertTrue(only_nops(decoder, bytes.fromhex("90 6690")))
        self.assertFalse(only_nops(decoder, bytes.fromhex("90 0f")))

    def test_address_control_keeps_unrelated_immediates(self):
        decoder = capstone.Cs(capstone.CS_ARCH_ARM64, capstone.CS_MODE_LITTLE_ENDIAN)
        page = bytes.fromhex("00000090")
        a = bytes.fromhex("00800091")
        b = bytes.fromhex("00000191")
        self.assertNotEqual(address_views(decoder, a)[1], address_views(decoder, b)[1])
        self.assertNotEqual(address_views(decoder, page + a)[0], address_views(decoder, page + b)[0])
        self.assertEqual(address_views(decoder, page + a)[1], address_views(decoder, page + b)[1])
        self.assertEqual(address_views(decoder, page + b"\x01"), (None, None, None))

    def test_numeric_controls_use_the_same_complete_subset(self):
        source = dict(name="f", project="demo", gcc="7", target="a", norm="same")
        rows = [dict(source, binary=f"file{i}", opt=f"O{i}") for i in range(4)]
        # A page offset change, an undecoded symbol, and a missing symbol.
        info = {
            "file0": (set(), [], {"f": ("a", "a", "x", "x")}),
            "file1": (set(), [], {"f": ("b", "b", "x", "x")}),
            "file2": (set(), [], {"f": ("c", None, None, None)}),
            "file3": (set(), [], {}),
        }
        counts = compare_symbols(rows, info)
        self.assertEqual(counts["possible_page_offset"], 1)
        self.assertEqual(counts["incomplete"], 2)
        self.assertEqual(counts["ambiguous_or_unavailable"], 3)
        controls = numeric_controls(rows, info)
        self.assertEqual({v["n"] for v in controls.values()}, {2})
        self.assertEqual(controls["pc"]["correct"], 2)
        self.assertEqual(controls["page"]["correct"], 1)

    def test_graph_identity_retains_block_boundaries_and_edges(self):
        row = dict(instruction_blocks=["a", "b c"],
                   adjacency_matrix=dict(row=[0], col=[1], data=[1], shape=[2, 2]))
        key = json_graph_key(row)
        self.assertEqual(key, graph_key(["a", "b c"], [(0, 1)]))
        self.assertNotEqual(key, graph_key(["a b", "c"], [(0, 1)]))
        self.assertNotEqual(key, graph_key(["a", "b c"], [(1, 0)]))

    def test_pairing_holds_target_and_compiler_version_fixed(self):
        row = dict(project="demo", name="f", target="a", gcc="7", opt="O2",
                   raw="1", block="1", decoded="1", asm="b1", pc_masked="b?",
                   literal_masked="b?", repair="b", norm="b", model="b")
        rows = [row, dict(row, opt="O3", raw="2", block="2", decoded="2", asm="b2"),
                dict(row, target="z"), dict(row, gcc="9")]
        counts, _ = compare_levels(rows)
        self.assertEqual(counts["total"]["pairs"], 1)
        self.assertEqual(counts["total"]["first_pc_masked"], 1)
        self.assertEqual(ceiling(rows, "model")["correct"], 3)
        self.assertEqual(ceiling(rows, "model", "asm")["correct"], 4)
