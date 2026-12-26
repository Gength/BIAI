"""Bounded numeric tokens for a separate Task 2 experiment.

The policy never looks at a file name, label, address range or split.
Only explicitly selected operations may retain numbers.
"""
import re

import capstone

from task2_arm64 import normalize_arm64


_STACK = {"sp", "wsp", "rsp", "esp"}
_SHIFTS = {"shl", "shr", "sar", "sal", "rol", "ror", "shld", "shrd",
           "lsl", "lsr", "asr", "extr"}
_SMALL = {"cmp", "cmn", "test", "tst", "and", "ands", "or", "orr", "xor", "eor",
          "bic", "imul", "sub", "subs"}
_NUMBER = re.compile(r"<(?:STACK|SHIFT|CONST):[PN][0-9]+>")


def _token(name, value):
    sign = "P" if value >= 0 else "N"
    return f"<{name}:{sign}{abs(value)}>"


def _stack_register(insn, op):
    return op.type == capstone.CS_OP_REG and insn.reg_name(op.reg) in _STACK


def format_immediate(insn, index, value, kind):
    """Keep shifts, small arithmetic constants and bounded stack adjustments.

    Non-stack memory, general ADD (including page-relative low bits on ARM),
    MOV, literal loads and all control-flow targets remain masked.
    """
    mnemonic = insn.mnemonic.lower()
    operands = insn.operands
    if kind == "shift" or (kind == "imm" and mnemonic in _SHIFTS):
        return _token("SHIFT", value) if 0 <= value <= 63 else "<IMM>"
    if kind == "disp":
        op = operands[index]
        if op.type != capstone.CS_OP_MEM and index:
            op = operands[index - 1]  # ARM post-indexed update
        is_stack = (op.type == capstone.CS_OP_MEM and op.mem.base
                    and insn.reg_name(op.mem.base) in _STACK)
    elif kind == "imm":
        is_stack = (mnemonic in ("add", "sub") and index in (1, 2)
                    and all(_stack_register(insn, op) for op in operands[:index]))
    else:
        raise ValueError(f"Unknown immediate kind {kind!r}")
    if is_stack and (abs(value) <= 64 or (abs(value) <= 4096 and value % 8 == 0)):
        return _token("STACK", value)
    if kind == "imm" and mnemonic in _SMALL and -16 <= value <= 16:
        return _token("CONST", value)
    return "<IMM>"


def _numeric_legacy(insn, original):
    """Change only existing <IMM> tokens, leaving legacy addressing intact."""
    if "<IMM>" not in original:
        return original
    mnemonic, _, text = original.partition(" ")
    parts = text.split(", ")
    if len(parts) != len(insn.operands):
        raise ValueError("Legacy operand count changed")
    for i, op in enumerate(insn.operands):
        if "<IMM>" not in parts[i]:
            continue
        if op.type == capstone.CS_OP_MEM:
            number = format_immediate(insn, i, op.mem.disp, "disp")
        elif op.type == capstone.CS_OP_IMM:
            kind = "disp" if getattr(insn, "post_index", False) and i and (
                insn.operands[i - 1].type == capstone.CS_OP_MEM) else "imm"
            number = format_immediate(insn, i, op.imm, kind)
        else:
            continue
        parts[i] = parts[i].replace("<IMM>", number)
    return mnemonic + " " + ", ".join(parts)


def render_variants(insn, arch, original):
    """Render addressing-only, numeric-only and combined variants in one pass."""
    numbers = _numeric_legacy(insn, original)
    if arch == "x64":
        return original, numbers, numbers
    if arch != "arm64":
        raise ValueError(arch)
    both = normalize_arm64(insn, format_immediate=format_immediate)
    address = _NUMBER.sub("<IMM>", both)
    return address, numbers, both
