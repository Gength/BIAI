"""ARM64 operand formatting for the separate Task 2 preprocessing run."""
from capstone import arm64


_EXTEND = {getattr(arm64, "ARM64_EXT_" + name): name.lower()
           for name in ("UXTB", "UXTH", "UXTW", "UXTX", "SXTB", "SXTH", "SXTW", "SXTX")}
_SHIFT = {getattr(arm64, "ARM64_SFT_" + name): name.lower()
          for name in ("LSL", "MSL", "LSR", "ASR", "ROR")}
_BRANCH = {"b", "bl", "cbz", "cbnz", "tbz", "tbnz", "svc", "hvc", "smc"}
_LITERAL = {"adr", "adrp", "ldr", "ldrsw", "prfm"}


def _mask(insn, index, value, kind):
    return "<IMM>"


def _modifiers(insn, index, op, number):
    # Capstone puts ARM64 extensions and shifts on the operand, not on
    # op.mem. Its UXTW/SXTW #n is stored as an extension plus LSL #n.
    parts = []
    if op.ext:
        parts.append(_EXTEND[op.ext])
    shift = op.shift
    if shift.type:
        if not op.ext or shift.type != arm64.ARM64_SFT_LSL:
            parts.append(_SHIFT[shift.type])
        parts.append(number(insn, index, shift.value, "shift"))
    return parts


def normalize_arm64(instruction, *, format_immediate=None):
    """Render a detailed Capstone ARM64 instruction or angr CapstoneInsn.

    The optional formatter receives (instruction, operand index, signed
    value, kind). Branch targets and PC-relative addresses are never sent
    to it. Post-index updates use the separate operand's index and "disp".
    """
    number = _mask if format_immediate is None else format_immediate
    mnemonic = instruction.mnemonic.lower()
    operands = instruction.operands
    rendered = []
    for i, op in enumerate(operands):
        if op.type == arm64.ARM64_OP_MEM:
            mem = op.mem
            parts = []
            if mem.base:
                parts.append(instruction.reg_name(mem.base).lower())
            if mem.index:
                parts.append(instruction.reg_name(mem.index).lower())
                parts.extend(_modifiers(instruction, i, op, number))
            if mem.base and (mem.disp or (instruction.writeback and not instruction.post_index)):
                parts.append(number(instruction, i, mem.disp, "disp"))
            # AsmTokenizer splits bracket contents at '+', and drops '!'.
            # Keep each modifier separately tokenizable, including writeback.
            value = "[" + ("+".join(parts) or "<ABS_MEM>") + "]"
            if instruction.writeback:
                value += " <POSTINDEX>" if instruction.post_index else " <PREINDEX>"
            rendered.append(value)
            continue
        if op.type == arm64.ARM64_OP_REG:
            value = instruction.reg_name(op.reg).lower()
        elif op.type == arm64.ARM64_OP_IMM:
            if mnemonic in _BRANCH or mnemonic.startswith(("b.", "bc.")):
                # TBZ/TBNZ also have a bit number before the target.
                value = "<TARGET>" if i == len(operands) - 1 else "<IMM>"
            elif instruction.post_index and i and operands[i - 1].type == arm64.ARM64_OP_MEM:
                value = number(instruction, i, op.imm, "disp")
            elif mnemonic in _LITERAL:
                value = "<IMM>"
            else:
                value = number(instruction, i, op.imm, "imm")
        else:
            rendered.append("<IMM>")
            continue
        rendered.append(value)
        if op.ext or op.shift.type:
            rendered.append(" ".join(_modifiers(instruction, i, op, number)))
    return mnemonic + (" " + ", ".join(rendered) if rendered else "")
