"""Optional O2/O3 ranking for Task 2. Pairs use indices into the split's function list."""
import json
import random

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from models.batch_sampler import WorkloadBatchSampler


def load_pairs(path, functions, platform):
    """Check the direction, disjointness and build identity of precomputed pairs.

    The split producer checks distinct encoded graph inputs. The function list
    uses (name, compiler, version, opt, arch, binary) in dataset-index order.
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a list of pairs")
    pairs, used = [], set()
    for pair in raw:
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(type(i) is not int or not 0 <= i < len(functions) for i in pair)):
            raise ValueError(f"{path}: invalid indices {pair}")
        i, j = pair
        if i == j or i in used or j in used:
            raise ValueError(f"{path}: overlapping pair {pair}")
        a, b = functions[i], functions[j]
        prefix, _, target = a[5].partition("_")
        if (a[:3] != b[:3] or a[1] != "gcc" or a[4] != platform or b[4] != platform
                or (a[3], b[3]) != ("O2", "O3") or not target or not prefix.endswith("-O2")
                or b[5] != prefix[:-1] + "3_" + target):
            raise ValueError(f"{path}: inconsistent O2/O3 pair {pair}")
        pairs.append((i, j))
        used.update(pair)
    return pairs


class IndexedGraphs(Dataset):
    """Carry the dataset index through shuffling and multi-worker prefetch."""

    def __init__(self, graphs):
        self.graphs = graphs

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        return index, self.graphs[index]


class PairedBatchSampler:
    """Keep ordered O2/O3 pairs together and use every graph once per epoch.

    Each full batch gets the same number of pairs, to within one. Pairs
    precede singleton examples, allowing subdivision at pair boundaries.
    The same-shape fast path is retained for the large singleton population.
    """

    def __init__(self, workloads, shapes, pairs, batch_size, node_budget, seed):
        if batch_size < 2 or batch_size % 2:
            raise ValueError("Ranking needs a positive even logical batch size")
        if len(workloads) != len(shapes) or node_budget <= 0:
            raise ValueError("Inconsistent workloads, shapes or node budget")
        self.workloads = workloads
        self.shapes = shapes
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.pairs = [(i, j) for i, j in pairs if shapes[i] + shapes[j] <= node_budget]
        self.skipped = len(pairs) - len(self.pairs)
        self.partners = dict(self.pairs)
        paired = {i for pair in self.pairs for i in pair}
        if len(paired) != 2 * len(self.pairs):
            raise ValueError("A graph belongs to multiple pairs")
        self.singles = [i for i in range(len(shapes)) if i not in paired]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return (len(self.shapes) + self.batch_size - 1) // self.batch_size

    def pair_count(self, indices):
        """Count and verify the contiguous, O2-first prefix in this batch."""
        n = 0
        while 2*n < len(indices) and indices[2*n] in self.partners:
            if 2*n+1 >= len(indices) or self.partners[indices[2*n]] != indices[2*n+1]:
                raise ValueError("An ordered training pair was split")
            n += 1
        return n

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        pairs, singles = self.pairs.copy(), self.singles.copy()
        rng.shuffle(pairs)
        rng.shuffle(singles)
        size = self.batch_size
        full, tail = divmod(len(self.shapes), size)
        # Fill full batches before assigning pairs to a short final batch.
        full_pairs = min(len(pairs), full * (size // 2))
        base, extra = divmod(full_pairs, max(1, full))
        batches = []
        p = s = 0
        for count, per_batch in ((extra, base + 1), (full - extra, base)):
            if not count:
                continue
            width = size - 2 * per_batch
            if width:
                pool = singles[s:s + count * width]
                s += len(pool)
                sampler = WorkloadBatchSampler(
                    [self.workloads[i] for i in pool], width, seed=rng.getrandbits(32),
                    shapes=[self.shapes[i] for i in pool])
                blocks = [[pool[i] for i in block] for block in sampler]
            else:
                blocks = [[] for _ in range(count)]
            if per_batch:
                # Match expensive pairs to light batches of singles.
                selected = pairs[p:p + count * per_batch]
                p += len(selected)
                selected.sort(key=lambda ij: self.workloads[ij[0]] + self.workloads[ij[1]],
                              reverse=True)
                blocks.sort(key=lambda b: sum(self.workloads[i] for i in b))
                for row in range(per_batch):
                    order = blocks if row % 2 == 0 else reversed(blocks)
                    for block, pair in zip(order, selected[row*count:(row+1)*count], strict=True):
                        block[:0] = pair
            batches.extend(blocks)
        rng.shuffle(batches)
        if tail:
            batches.append([i for pair in pairs[p:] for i in pair] + singles[s:])
        return iter(batches)


def rank_loss_sum(logits, n_pairs):
    """Sum pair losses in FP32, to be divided once by the logical pair count."""
    pair_logits = logits[:2 * n_pairs].float()
    scores = pair_logits[:, 3] - pair_logits[:, 2]
    return F.softplus(scores[::2] - scores[1::2]).sum()


def validation_metrics(logits, labels, indices, pairs):
    """Reassemble dataset order after the normal shape-bucketed validation pass."""
    order = torch.as_tensor(indices, dtype=torch.long).argsort()
    if not torch.equal(torch.as_tensor(indices)[order], torch.arange(len(labels))):
        raise ValueError("Validation indices must cover the split exactly once")
    y = labels[order]
    scores = logits[order].float()
    top = scores.argmax(dim=1)
    recall = {}
    for c in range(4):
        mask = y == c
        recall[f"O{c}"] = (top[mask] == c).float().mean().item() if mask.any() else None
    result = dict(recall=recall, pairs=len(pairs), both_correct_rate=None, order_accuracy=None)
    if pairs:
        i, j = torch.tensor(pairs, dtype=torch.long).T
        if not ((y[i] == 2) & (y[j] == 3)).all():
            raise ValueError("Validation pair has reversed or missing O2/O3 labels")
        margin = scores[:, 3] - scores[:, 2]
        wins = (margin[j] > margin[i]).sum().item()
        ties = (margin[j] == margin[i]).sum().item()
        both = ((top[i] == 2) & (top[j] == 3)).sum().item()
        result.update(both_correct=both, both_correct_rate=both / len(pairs),
                      ordered=wins, ties=ties, order_accuracy=(wins + 0.5 * ties) / len(pairs))
    return result
