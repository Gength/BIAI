"""One-step worst-node Task 2 GPU memory test."""
import argparse
import json
import os
from pathlib import Path
import sys

EXPECTED_ALLOCATOR = "expandable_segments:False"
if os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != EXPECTED_ALLOCATOR:
    raise RuntimeError(
        "set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False before launch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from models.bert import BERTForPretraining, build_bert_config
from models.model import CFGFusionModel
from models.trainer import _configure_cuda_backend


def gib(value):
    return round(value / 1024 ** 3, 3)


def make_graph(nodes, seq_len, vocab_size, device):
    ids = torch.randint(
        5, vocab_size, (nodes, seq_len), dtype=torch.long, device=device)
    adjacency = torch.zeros(nodes, nodes, dtype=torch.float32, device=device)
    positions = torch.arange(nodes - 1, device=device)
    adjacency[positions, positions + 1] = 1.0
    return ids, adjacency


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=1000)
    parser.add_argument("--graphs", type=int, default=10)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=967)
    parser.add_argument("--checkpoint-threshold", type=int, default=6000)
    parser.add_argument("--order-area-budget", type=int, default=10_000_000)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA is not available", file=sys.stderr)
        return 3
    device = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    _configure_cuda_backend(device)

    bert_config = build_bert_config(
        vocab_size=args.vocab_size, seq_len=args.seq_len, d_model=128,
        n_layers=12, heads=8, ff_dim=256)
    model = CFGFusionModel(
        BERTForPretraining(bert_config, num_gc_classes=8),
        d_model=128, mpnn_readout_dim=64, cnn_out=32, hidden_dim=64,
        checkpoint_node_threshold=args.checkpoint_threshold,
        order_batch_area_budget=args.order_area_budget).to(device).train()
    classifier = torch.nn.Linear(64, 4).to(device).train()
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(classifier.parameters()),
        lr=1e-4, fused=True)
    graphs = [make_graph(
        args.nodes, args.seq_len, args.vocab_size, device)
        for _ in range(args.graphs)]
    input_ids, adjacencies = map(list, zip(*graphs))
    labels = torch.arange(args.graphs, device=device) % 4

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    free_before, total_memory = torch.cuda.mem_get_info(device)
    optimizer.zero_grad(set_to_none=True)
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = classifier(model(input_ids, adjacencies))
            loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize(device)
    except torch.OutOfMemoryError as error:
        torch.cuda.synchronize(device)
        print(json.dumps({
            "status": "oom",
            "stage": "task2",
            "nodes_per_graph": args.nodes,
            "graphs": args.graphs,
            "total_nodes": args.nodes * args.graphs,
            "peak_allocated_gib": gib(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_gib": gib(torch.cuda.max_memory_reserved(device)),
            "error": str(error),
        }, indent=2))
        return 2

    free_after, _ = torch.cuda.mem_get_info(device)
    print(json.dumps({
        "status": "ok",
        "device": torch.cuda.get_device_name(device),
        "stage": "task2",
        "nodes_per_graph": args.nodes,
        "graphs": args.graphs,
        "total_nodes": args.nodes * args.graphs,
        "seq_len": args.seq_len,
        "allocator": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
        "checkpoint_node_threshold": args.checkpoint_threshold,
        "gradient_checkpointing": model.bert.bert.is_gradient_checkpointing,
        "order_batch_area_budget": args.order_area_budget,
        "amp_dtype": "bfloat16",
        "fused_adam": True,
        "loss": float(loss.detach()),
        "total_memory_gib": gib(total_memory),
        "free_before_gib": gib(free_before),
        "free_after_gib": gib(free_after),
        "peak_allocated_gib": gib(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_gib": gib(torch.cuda.max_memory_reserved(device)),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
