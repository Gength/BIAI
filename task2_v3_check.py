"""Read back the candidate archive and smoke-test actual training batches on CPU."""
import math
import sys

from cluster_pipeline import job_storage
from task2_v3_index import validate_run
from train_task2_combined import RANK_WEIGHT, stage_repaired


def verify(workspace, scratch, run):
    data = stage_repaired(run, scratch)
    out = scratch / "outputs"
    import torch
    import bert4_task2 as task
    from bert4_pretrain import Config as PretrainConfig
    from models.bert import build_bert_config
    from models.dataset import FunctionDataset, opt_arch_combinations
    from models.task2_ranking import IndexedGraphs, PairedBatchSampler, load_pairs

    torch.set_num_threads(1)
    torch.manual_seed(42)
    config, pre = task.Config(), PretrainConfig()
    if (pre.resume or pre.train_sample_ratio != 1 or pre.val_sample_ratio != 1 or
            (pre.batch_size, pre.epochs, config.batch_size, config.epochs) != (32, 10, 10, 15)):
        raise ValueError("Unexpected training schedule")
    tok = task.AsmTokenizer(vocab_file=pre.vocab_file)
    inputs = dict(dataset_path=pre.train_jsonl, function_idx_mapping_path=pre.train_mapping,
                  tokenizer=tok)
    dataset = FunctionDataset(**inputs)
    if (len(dataset) != sum(data["counts"]["train"].values()) or
            tok.vocab_size != data["vocab_size"] or dataset[0]["opt_arch_idx"] not in range(8)):
        raise ValueError("BERT training data did not survive archive readback")
    print("BERT full training records", len(dataset), "train vocabulary", tok.vocab_size)
    config.rank_weight, config.node_budget, config.use_amp = RANK_WEIGHT, 1536, False
    for arch in ("x64", "arm64"):
        graphs = task.Task2Dataset(function_list_path=out / f"task2-{arch}-train-functions.pkl", **inputs)
        pairs = load_pairs(out / f"task2-{arch}-train-pairs.json", graphs.functions, arch)
        if (len(graphs) != data["counts"]["train"][arch]
                or len(pairs) != data["pairs"]["train"][arch]["pairs"]):
            raise ValueError("Task 2 training list or pair count changed")
        # Use actual training pairs for an ephemeral one-step plumbing check.
        selected = []
        for i, j in pairs:
            a, b = graphs[i], graphs[j]
            if a[0].size(0) + b[0].size(0) <= 64:
                selected.extend((a, b))
            if len(selected) == 10:
                break
        if len(selected) != 10:
            raise ValueError("Not enough small training pairs")
        sizes = [len(g[0]) for g in selected]
        paired = [(i, i+1) for i in range(0, 10, 2)]
        sampler = PairedBatchSampler(sizes, sizes, paired, 10, 1536, 42)
        loader = task.DataLoader(IndexedGraphs(selected), batch_sampler=sampler,
                                 collate_fn=task.collate_indexed)
        bert = task.BERTForPretraining(build_bert_config(tok.vocab_size),
                                       num_gc_classes=len(opt_arch_combinations))
        net = task.CFGFusionModel(bert)
        head = torch.nn.Linear(config.graph_hidden_dim, 4)
        opt = torch.optim.Adam([*net.parameters(), *head.parameters()], lr=config.lr)
        diagnostics = {}
        loss, _ = task.run_epoch(net, head, loader, torch.device("cpu"), True, config,
                                 opt, diagnostics=diagnostics)
        if not math.isfinite(loss) or diagnostics["ranked_pairs"] != 5:
            raise ValueError("Invalid training loss")
        metrics = {}
        task.run_epoch(net, head, loader, torch.device("cpu"), False, config,
                       diagnostics=metrics, val_pairs=paired)
        if metrics["pairs"] != 5:
            raise ValueError("Validation pair logic failed")
        print(f"CPU check {arch} passed, {len(graphs)} train rows, {len(pairs)} eligible pairs")
    print("Archive readback and one-step checks complete. No trial weights saved.")


if __name__ == "__main__":
    with job_storage() as (workspace, scratch):
        verify(workspace, scratch, validate_run(workspace, sys.argv[1]))
