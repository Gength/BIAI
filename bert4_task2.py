"""Task 2 (paper): graph classification of the optimization option (O0-O3).

The graph embedding (CFGFusionModel) is classified with softmax + cross
entropy; the two platforms (x64 / arm64) are trained and evaluated
separately, as the paper reports them separately (Table 3).

Usage:
    uv run python bert4_task2.py --platform x64
    uv run python bert4_task2.py --platform arm64
    uv run python bert4_task2.py --platform x64 --shared-gpu --rank-weight 0.2
"""
import argparse
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.batch_sampler import WorkloadBatchSampler
from models.tokenizer import AsmTokenizer
from models.bert import BERTForPretraining
from models.checkpoint_utils import backup_existing, clear_completion_marker
from models.model import CFGFusionModel
from models.graph_dataset import Task2Dataset
from models.task2_ranking import (
    IndexedGraphs, PairedBatchSampler, load_pairs, rank_loss_sum, validation_metrics,
)
from models.trainer import (
    _build_adam, _configure_cuda_backend, _resolve_amp_dtype, _resolve_device,
    make_progress,
)
from paths import OUTPUT_DIR


class Config:
    seq_len = 128
    d_model = 128
    mpnn_readout_dim = 64
    cnn_out = 32
    graph_hidden_dim = 64
    checkpoint_node_threshold = 6000
    order_batch_area_budget = 10_000_000
    num_classes = 4  # O0, O1, O2, O3

    batch_size = 10   # paper: batch size 10
    rank_weight = 0.0  # optional extension, off for the paper baseline
    epochs = 15
    lr = 1e-4
    weight_decay = 0.0         # paper specifies Adam, with no weight decay
    betas = (0.9, 0.999)
    seed = 42
    num_workers = 8            # 175GB host RAM / 32 CPU allocation
    prefetch_factor = 4
    device = "cuda"
    use_amp = True
    amp_dtype = "bfloat16"
    fused_adam = True
    node_budget = 10_000    # full worst-case logical batch: 10*1000 nodes
    pretrained_path = os.path.join(OUTPUT_DIR, "bert4-pretrain-hf", "bert-best")
    checkpoint_save_path = os.path.join(OUTPUT_DIR, "bert4-task2-hf")


def configure_shared_gpu(config, device):
    """Keep two independent trainers within one H100 allocation."""
    if device.type != "cuda" or device.index not in (None, 0) or torch.cuda.device_count() != 1:
        raise RuntimeError("Shared Task 2 training requires exactly one visible GPU")
    # Leave room for both CUDA contexts and allocations outside PyTorch.
    # Slurm's only visible device is always logical index 0. The allocator
    # requires an explicit index, even when the trainer uses torch.device("cuda").
    torch.cuda.memory.set_per_process_memory_fraction(0.45, 0)
    config.node_budget = 1536
    config.checkpoint_node_threshold = 1536
    config.num_workers = 6
    print(f"Shared GPU: {torch.cuda.get_device_properties(0).uuid}, "
          f"allocator limit 45%, node budget {config.node_budget}, "
          f"logical batch {config.batch_size}")


def collate(batch):
    """batch: list of (input_ids [N,L], adj COO, label) -> variable-size lists."""
    ids_list = [ids for ids, _, _ in batch]
    adj_list = [adj for _, adj, _ in batch]
    labels = torch.tensor([lbl.item() for _, _, lbl in batch], dtype=torch.long)
    return ids_list, adj_list, labels


def collate_indexed(batch):
    indices, graphs = zip(*batch)
    return (*collate(graphs), indices)


def _loader_kwargs(config, device, indexed=False):
    """DataLoader settings shared by train/validation/test."""
    workers = config.num_workers
    kwargs = {
        "num_workers": workers,
        "collate_fn": collate_indexed if indexed else collate,
        "pin_memory": device.type == "cuda",
    }
    if workers > 0:
        kwargs["prefetch_factor"] = config.prefetch_factor
        kwargs["persistent_workers"] = True
    return kwargs


def _pack_by_node_budget(ids, adj, labels, budget, pair_count=0):
    """Split for memory while treating each O2/O3 pair in the prefix as one unit."""
    groups = []
    start = pos = current_nodes = 0
    while pos < len(ids):
        paired = pos < 2 * pair_count
        end = pos + (2 if paired else 1)
        n_nodes = sum(t.shape[0] for t in ids[pos:end])
        if paired and (n_nodes > budget or end > len(ids)):
            raise ValueError("Invalid pair or insufficient node budget")
        if start < pos and current_nodes + n_nodes > budget:
            groups.append((ids[start:pos], adj[start:pos], list(labels[start:pos])))
            start = pos
            current_nodes = 0
        current_nodes += n_nodes
        pos = end
    if start < pos:
        groups.append((ids[start:pos], adj[start:pos], list(labels[start:pos])))
    return groups


def run_epoch(model, classifier, loader, device, train, config, optim=None,
              scaler=None, epoch=None, phase=None, diagnostics=None, val_pairs=None):
    if train:
        model.train()
        classifier.train()
    else:
        model.eval()
        classifier.eval()
    phase = phase or ("train" if train else "valid")
    desc = (f"Epoch {epoch + 1}/{config.epochs} [{phase}]"
            if epoch is not None else f"[{phase}]")
    total_loss, correct, total = 0.0, 0, 0
    rank_weight = getattr(config, "rank_weight", 0.0) if train else 0.0
    rank_total, ranked, rank_contribution = 0.0, 0, 0.0
    indices, targets, scores = [], [], []
    confusion = (torch.zeros((4, 4), dtype=torch.long)
                 if phase == "test" and diagnostics is not None and not train else None)
    use_amp = bool(config.use_amp and device.type == "cuda")
    amp_dtype = _resolve_amp_dtype(config, device)
    for batch in make_progress(loader, desc):
        ids, adj, labels = batch[:3]
        pair_count = loader.batch_sampler.pair_count(batch[3]) if rank_weight else 0
        if pair_count:
            ordered = labels[:2 * pair_count].view(-1, 2)
            if not ((ordered[:, 0] == 2) & (ordered[:, 1] == 3)).all():
                raise ValueError("Unexpected labels for training pairs")
        if val_pairs is not None:
            if train:
                raise ValueError("Validation pairs cannot enter training")
            indices.extend(batch[3])
            targets.append(labels)
        ids = [t.to(device, non_blocking=True) for t in ids]
        labels = labels.to(device, non_blocking=True)
        groups = _pack_by_node_budget(
            ids, adj, labels, getattr(config, "node_budget", 900), pair_count)
        n_batch = labels.size(0)
        remaining = pair_count
        if train:
            if optim is None:
                raise ValueError("training requires an optimizer")
            optim.zero_grad(set_to_none=True)
        for ids_g, adj_g, labels_g in groups:
            labels_g = torch.stack(labels_g).to(device)
            with torch.set_grad_enabled(train):
                with torch.amp.autocast(
                        device.type, enabled=use_amp,
                        dtype=amp_dtype):
                    emb = model(ids_g, adj_g)
                    logits = classifier(emb)
                    loss = nn.functional.cross_entropy(logits, labels_g)
                    backward_loss = loss * (labels_g.size(0) / n_batch)
                if remaining:
                    # The whole batch optimizes mean CE + weight * mean pair loss.
                    # Neither denominator depends on the number of memory groups.
                    group_pairs = min(remaining, len(ids_g) // 2)
                    rank_sum = rank_loss_sum(logits, group_pairs)
                    backward_loss = backward_loss + rank_weight * rank_sum / pair_count
                    value = rank_sum.detach().item()
                    rank_total += value
                    rank_contribution += rank_weight * value * n_batch / pair_count
                    remaining -= group_pairs
                    ranked += group_pairs
            if val_pairs is not None:
                scores.append(logits.detach().cpu())
            if confusion is not None:
                bins = (4 * labels_g + logits.argmax(dim=1)).cpu()
                confusion += torch.bincount(bins, minlength=16).view(4, 4)
            if train:
                if use_amp:
                    scaler.scale(backward_loss).backward()
                else:
                    backward_loss.backward()
            total_loss += loss.item() * labels_g.size(0)
            correct += (logits.argmax(dim=1) == labels_g).sum().item()
            total += labels_g.size(0)
        if train:
            if use_amp:
                scaler.step(optim)
                scaler.update()
            else:
                optim.step()
    if rank_weight and ranked != len(loader.batch_sampler.pairs):
        raise RuntimeError("Training epoch did not cover all eligible pairs")
    if diagnostics is not None:
        if train:
            diagnostics.update(ce=total_loss / max(total, 1), ranked_pairs=ranked,
                               pair_loss=rank_total / ranked if ranked else None)
        elif val_pairs is not None:
            diagnostics.update(validation_metrics(torch.cat(scores), torch.cat(targets),
                                                  indices, val_pairs))
        elif confusion is not None:
            if confusion.sum().item() != total or confusion.trace().item() != correct:
                raise ValueError("Inconsistent test confusion matrix")
            diagnostics.update(n=total, correct=correct, matrix=confusion.tolist(),
                               recall={f"O{i}": int(row[i]) / int(row.sum()) if row.sum() else None
                                       for i, row in enumerate(confusion)})
    return (total_loss + rank_contribution) / max(total, 1), correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description="Task2: optimization-level classification")
    parser.add_argument("--platform", choices=["x64", "arm64"], default="x64")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shared-gpu", action="store_true",
                        help="share a single GPU with the other Task 2 platform")
    parser.add_argument("--rank-weight", type=float, default=0.0,
                        help="O2/O3 logistic ranking loss coefficient (training only)")
    parser.add_argument("--test-details", help="write the held-out confusion matrix during --eval")
    parser.add_argument("--eval", action="store_true",
                        help="evaluate the best checkpoint on the test split")
    args = parser.parse_args()
    config = Config()
    if not math.isfinite(args.rank_weight) or args.rank_weight < 0:
        parser.error("--rank-weight must be a nonnegative finite number")
    config.rank_weight = args.rank_weight
    device = _resolve_device(args.device)
    if args.shared_gpu:
        configure_shared_gpu(config, device)
    _configure_cuda_backend(device)
    config.amp_dtype = _resolve_amp_dtype(config, device)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    tokenizer = AsmTokenizer(vocab_file=os.path.join(OUTPUT_DIR, "baseline-vocab.txt"))
    print(f"Vocab size: {len(tokenizer.vocab)}")

    def make_dataset(split):
        return Task2Dataset(
            function_list_path=os.path.join(
                OUTPUT_DIR, f"task2-{args.platform}-{split}-functions.pkl"),
            dataset_path=os.path.join(OUTPUT_DIR, f"baseline-{split}.jsonl"),
            function_idx_mapping_path=os.path.join(
                OUTPUT_DIR, f"{split}-function-idx-mapping.pkl"),
            tokenizer=tokenizer, seq_len=config.seq_len,
        )

    if args.eval:
        test_ds = make_dataset("test")
        print(f"Task2-{args.platform}: test={len(test_ds)}")
        checkpoint = torch.load(
            os.path.join(config.checkpoint_save_path,
                         f"CFGFusion-task2-{args.platform}-best.pth"),
            map_location=device, weights_only=True)
        bert = BERTForPretraining.from_pretrained(config.pretrained_path)
        model = CFGFusionModel(bert, d_model=config.d_model,
                               mpnn_readout_dim=config.mpnn_readout_dim,
                               cnn_out=config.cnn_out,
                               hidden_dim=config.graph_hidden_dim,
                               checkpoint_node_threshold=(
                                   config.checkpoint_node_threshold),
                               order_batch_area_budget=(
                                   config.order_batch_area_budget)).to(device)
        classifier = nn.Linear(config.graph_hidden_dim, config.num_classes).to(device)
        model.load_state_dict(checkpoint["model"])
        classifier.load_state_dict(checkpoint["classifier"])
        test_loader = DataLoader(test_ds, batch_sampler=WorkloadBatchSampler(
                                    test_ds.graph_sizes(), config.batch_size,
                                    shuffle=False, seed=config.seed,
                                    shapes=test_ds.graph_shapes()),
                                **_loader_kwargs(config, device))
        details = {} if args.test_details else None
        loss, acc = run_epoch(model, classifier, test_loader, device, False,
                              config, phase="test", diagnostics=details)
        print(f"Task2-{args.platform} test: loss {loss:.4f} accuracy {acc:.4f}")
        if details is not None:
            details.update(accuracy=acc, loss=loss, platform=args.platform)
            with open(args.test_details, "w") as f:
                json.dump(details, f, allow_nan=False)
        return

    train_ds = make_dataset("train")
    val_ds = make_dataset("val")
    print(f"Task2-{args.platform}: train={len(train_ds)} val={len(val_ds)}")
    val_pairs = None
    if config.rank_weight:
        def pairs_for(split, dataset):
            return load_pairs(os.path.join(OUTPUT_DIR, f"task2-{args.platform}-{split}-pairs.json"),
                              dataset.functions, args.platform)
        train_pairs = pairs_for("train", train_ds)
        val_pairs = pairs_for("val", val_ds)
        train_sampler = PairedBatchSampler(
            train_ds.graph_sizes(), train_ds.graph_shapes(), train_pairs,
            config.batch_size, config.node_budget, config.seed)
        print(f"O2/O3 rank weight={config.rank_weight} eligible={len(train_sampler.pairs)} "
              f"skipped_over_budget={train_sampler.skipped} val_pairs={len(val_pairs)}")
    else:
        train_sampler = WorkloadBatchSampler(
            train_ds.graph_sizes(), config.batch_size, shuffle=True, seed=config.seed,
            shapes=train_ds.graph_shapes())
    val_sampler = WorkloadBatchSampler(
        val_ds.graph_sizes(), config.batch_size, shuffle=False, seed=config.seed,
        shapes=val_ds.graph_shapes())

    bert = BERTForPretraining.from_pretrained(config.pretrained_path)
    model = CFGFusionModel(bert, d_model=config.d_model,
                           mpnn_readout_dim=config.mpnn_readout_dim,
                           cnn_out=config.cnn_out,
                           hidden_dim=config.graph_hidden_dim,
                           checkpoint_node_threshold=(
                               config.checkpoint_node_threshold),
                           order_batch_area_budget=(
                               config.order_batch_area_budget)).to(device)
    classifier = nn.Linear(config.graph_hidden_dim, config.num_classes).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in classifier.parameters()):,}")

    backup_existing(os.path.join(
        config.checkpoint_save_path,
        f"CFGFusion-task2-{args.platform}-best.pth"))
    clear_completion_marker(os.path.join(
        config.checkpoint_save_path,
        f"train-done-{args.platform}.json"))

    params = list(model.parameters()) + list(classifier.parameters())
    optim = _build_adam(params, config, device)
    use_amp = bool(config.use_amp and device.type == "cuda")
    scaler = (torch.amp.GradScaler(
        "cuda", enabled=use_amp and config.amp_dtype == torch.float16)
        if use_amp else None)

    if config.rank_weight:
        train_ds, val_ds = IndexedGraphs(train_ds), IndexedGraphs(val_ds)
    kwargs = _loader_kwargs(config, device, indexed=bool(config.rank_weight))
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, **kwargs)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, **kwargs)

    best_acc = -1.0
    best_epoch, history = None, []
    os.makedirs(config.checkpoint_save_path, exist_ok=True)
    for epoch in range(config.epochs):
        train_loader.batch_sampler.set_epoch(epoch)
        train_metrics = {} if config.rank_weight else None
        val_metrics = {} if config.rank_weight else None
        tr_loss, tr_acc = run_epoch(model, classifier, train_loader, device,
                                    True, config, optim, scaler, epoch=epoch,
                                    diagnostics=train_metrics)
        va_loss, va_acc = run_epoch(model, classifier, val_loader, device,
                                    False, config, epoch=epoch, diagnostics=val_metrics,
                                    val_pairs=val_pairs)
        print(f"Epoch {epoch + 1}/{config.epochs} [{args.platform}] "
              f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f}")
        if config.rank_weight:
            record = dict(epoch=epoch + 1, train=train_metrics,
                          val=dict(accuracy=va_acc, **val_metrics))
            print("O2/O3 diagnostics", json.dumps(record, allow_nan=False))
            history.append(record)
        if va_acc > best_acc:
            best_acc = va_acc
            best_epoch = epoch + 1
            path = os.path.join(config.checkpoint_save_path,
                                f"CFGFusion-task2-{args.platform}-best.pth")
            torch.save({"model": model.state_dict(),
                        "classifier": classifier.state_dict()}, path)
            print(f"Saved best model to {path}")
    print(f"Best val accuracy ({args.platform}): {best_acc:.4f}")
    marker = dict(epochs=config.epochs, best_acc=best_acc)
    if config.rank_weight:
        marker.update(rank_weight=config.rank_weight, best_epoch=best_epoch, history=history,
                      skipped_over_budget=train_sampler.skipped)
    with open(os.path.join(config.checkpoint_save_path, f"train-done-{args.platform}.json"), "w") as f:
        json.dump(marker, f, allow_nan=False)


if __name__ == "__main__":
    main()
