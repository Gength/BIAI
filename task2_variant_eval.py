"""Validation-only diagnostics for each Task 2 preprocessing variant.

The ceilings assume one prediction per distinct graph input. They use the
validation labels for counting only and are not estimates of model accuracy.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from audit_task2 import SplitUnpickler, fingerprint
from models.graph_dataset import _process_graph
from models.tokenizer import AsmTokenizer, SPECIAL_TOKEN_ATTRS


_PLATFORMS = ("x64", "arm64")
_LEVELS = ("O0", "O1", "O2", "O3")
_SEQ_LEN = 128


def _validation_labels(path):
    with path.open("rb") as stream:
        index = SplitUnpickler(stream).load()
    labels = [None] * len(index)
    for key, i in index.items():
        if type(i) is not int or not 0 <= i < len(labels) or labels[i] is not None:
            raise ValueError(f"Invalid validation row index {i!r}")
        _, _, _, opt, arch, _ = key
        if arch not in _PLATFORMS or opt not in _LEVELS:
            raise ValueError(f"Unsupported validation label {(arch, opt)}")
        labels[i] = arch, opt
    return labels


def _encoded_graph(dataset, row):
    blocks = row["instruction_blocks"]
    if row["adjacency_matrix"]["shape"] != [len(blocks), len(blocks)]:
        raise ValueError("Validation graph shape does not match the number of blocks")
    ids, adj = _process_graph(dataset, row)
    # Match the trained pipeline's native node order and coalesced sparse edges.
    digest = sha256()
    for tensor in (ids, adj.indices(), adj.values()):
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())

    tokenizer = dataset.tokenizer
    vocab = tokenizer.vocab
    limit = dataset.seq_len - 2  # CLS and SEP
    stats = Counter(blocks=len(blocks), tokens=0, oov_tokens=0, truncated_blocks=0,
                    retained_tokens=0, retained_oov_tokens=0)
    for block in blocks:
        tokens = tokenizer._tokenize(block)
        retained = min(limit, len(tokens))
        unknown = sum(t not in vocab for t in tokens[:retained])
        stats["tokens"] += len(tokens)
        stats["oov_tokens"] += unknown + sum(t not in vocab for t in tokens[retained:])
        stats["truncated_blocks"] += len(tokens) > limit
        stats["retained_tokens"] += retained
        stats["retained_oov_tokens"] += unknown
    return digest.digest(), stats


def _percent(part, total):
    return round(100 * part / total, 4) if total else None


def _summarize(groups, stats, vocab_size):
    counts = list(groups.values())
    n = sum(sum(c.values()) for c in counts)
    correct = sum(max(c.values()) for c in counts)
    conflicts = sum(sum(c.values()) for c in counts if len(c) > 1)
    # Restrict the denominator and all overlap counts to O2/O3 instances.
    # Other levels in the same graph group do not change this binary task.
    subset = [c for c in counts if c["O2"] or c["O3"]]
    both = [c for c in subset if c["O2"] and c["O3"]]
    o23_n = sum(c["O2"] + c["O3"] for c in subset)
    o23_correct = sum(max(c["O2"], c["O3"]) for c in subset)
    o2 = sum(c["O2"] for c in both)
    o3 = sum(c["O3"] for c in both)
    return dict(
        n=n, distinct=len(counts), conflicts=conflicts, correct=correct,
        upper=_percent(correct, n), conflict_pct=_percent(conflicts, n),
        o23_n=o23_n, o23_distinct=len(subset), o23_groups=len(both),
        o2_conflicts=o2, o3_conflicts=o3, o23_conflicts=o2 + o3,
        o23_conflict_pct=_percent(o2 + o3, o23_n), o23_correct=o23_correct,
        o23_upper=_percent(o23_correct, o23_n), vocab_size=vocab_size,
        blocks=stats["blocks"], truncated_blocks=stats["truncated_blocks"],
        truncated_pct=_percent(stats["truncated_blocks"], stats["blocks"]),
        tokens=stats["tokens"], oov_tokens=stats["oov_tokens"],
        oov_pct=_percent(stats["oov_tokens"], stats["tokens"]),
        retained_tokens=stats["retained_tokens"], retained_oov_tokens=stats["retained_oov_tokens"],
        retained_oov_pct=_percent(stats["retained_oov_tokens"], stats["retained_tokens"]),
    )


def evaluate_variant(output_dir):
    """Return metrics by platform for one local outputs/ directory.

    Counts are weighted by original validation instances, including repeated
    graphs. Token counts exclude special tokens and padding. The retained_*
    fields exclude content beyond the 126-token limit. Rates and upper bounds
    are percentages, or None for empty denominators.
    """
    root = Path(output_dir)
    labels = _validation_labels(root / "val-function-idx-mapping.pkl")
    vocab = root / "baseline-vocab.txt"
    if not vocab.is_file():
        raise FileNotFoundError(vocab)
    tokenizer = AsmTokenizer(vocab_file=str(vocab))
    if any(token not in tokenizer.vocab for _, token in SPECIAL_TOKEN_ATTRS):
        raise ValueError("Missing special tokens in the training vocabulary")
    tokenizer._tokenize = lru_cache(maxsize=25000)(tokenizer._tokenize)
    dataset = SimpleNamespace(tokenizer=tokenizer, seq_len=_SEQ_LEN)
    groups = {a: defaultdict(Counter) for a in _PLATFORMS}
    stats = {a: Counter() for a in _PLATFORMS}
    memo = {}
    with (root / "baseline-val.jsonl").open("rb") as stream:
        for i, ((arch, opt), line) in enumerate(zip(labels, stream, strict=True)):
            row = json.loads(line)
            if (row["arch"], row["opt"]) != (arch, opt):
                raise ValueError(f"Validation label disagrees with index at row {i}")
            raw = fingerprint([row["instruction_blocks"], row["adjacency_matrix"]])
            if raw not in memo:
                memo[raw] = _encoded_graph(dataset, row)
            key, token_counts = memo[raw]
            groups[arch][key][opt] += 1
            stats[arch].update(token_counts)
    return {a: _summarize(groups[a], stats[a], len(tokenizer.vocab)) for a in _PLATFORMS}
