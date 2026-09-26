"""Trainers for BERT pre-training (4 tasks) and siamese fine-tuning.

Pre-training: fixed learning rate 1e-4 (paper setting), optional linear
warmup + cosine decay, AMP on CUDA, wandb optional.
Fine-tuning: siamese CosineEmbeddingLoss (paper task 1 setup).
"""
import math
import os
import random
import json
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers.optimization import get_linear_schedule_with_warmup

from models.collatefn import (
    MLMCollateFn, ANPCollateFn, BIGCollateFn, GCCollateFn,
    CombinedCollateFn, sparse_pair_collate_fn,
)
from models.dataset import TaskDataset
from models.batch_sampler import WorkloadBatchSampler
from models.retrieval import evaluate_retrieval, load_function_keys


def _resolve_device(device):
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, torch.device):
        return device
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        print(f"[trainer] CUDA requested but unavailable, falling back to CPU")
        return torch.device("cpu")
    return dev


def _configure_cuda_backend(device):
    """Enable H100-friendly math paths without changing tensor shapes."""
    if device.type != "cuda":
        return
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def _resolve_amp_dtype(config, device):
    """Resolve the requested AMP dtype, falling back on older CUDA GPUs."""
    value = getattr(config, "amp_dtype", "float16")
    if isinstance(value, torch.dtype):
        dtype = value
    else:
        name = str(value).lower().replace("torch.", "")
        aliases = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        if name not in aliases:
            raise ValueError(f"unsupported amp_dtype: {value!r}")
        dtype = aliases[name]
    if (device.type == "cuda" and dtype == torch.bfloat16
            and not torch.cuda.is_bf16_supported()):
        print("[trainer] BF16 unavailable; falling back to FP16")
        return torch.float16
    return dtype


def _build_adam(parameters, config, device):
    """Construct paper-aligned Adam with the fused CUDA kernel when enabled."""
    kwargs = {
        "lr": config.lr,
        "betas": config.betas,
        "weight_decay": config.weight_decay,
    }
    if device.type == "cuda" and getattr(config, "fused_adam", False):
        kwargs["fused"] = True
    return torch.optim.Adam(parameters, **kwargs)


def make_progress(iterable, desc, total=None):
    """tqdm progress bar that also renders inside Slurm log files.

    tqdm auto-disables itself when stderr is not a TTY, but all pipeline
    training is redirected to a log, so force it on.  Non-TTY output is
    throttled to one line per minute to keep the log readable.
    """
    tty = getattr(sys.stderr, "isatty", lambda: False)()
    return tqdm(
        iterable,
        desc=desc,
        total=total,
        disable=False,
        dynamic_ncols=tty,
        mininterval=0.1 if tty else 60.0,
        unit="batch",
    )


class BERTPretrainTrainer:
    """Train `BERTForPretraining` on the four tasks (MLM/ANP/BIG/GC)."""

    def __init__(self, model, tokenizer, config):
        self.config = config
        self.device = _resolve_device(config.device)
        _configure_cuda_backend(self.device)
        self.model = model.to(self.device)
        self.tokenizer = tokenizer

        self.optim = _build_adam(self.model.parameters(), config, self.device)
        self.scheduler = None  # created in train() once the dataset size is known

        self.use_amp = getattr(config, "use_amp", True) and self.device.type == "cuda"
        self.amp_dtype = _resolve_amp_dtype(config, self.device)
        self.scaler = (torch.amp.GradScaler(
            "cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)
            if self.use_amp else None)
        self.loss_weights = getattr(config, "loss_weights", None) or {
            "mlm": 1.0, "anp": 1.0, "big": 1.0, "gc": 1.0,
        }
        self.enabled_tasks = [t for t in ("mlm", "anp", "big", "gc")
                              if getattr(config, f"train_{t}", True)]

        # wandb (offline by default, like the previous setup)
        self.use_wandb = getattr(config, "use_wandb", False)
        if self.use_wandb:
            import wandb
            os.environ.setdefault("WANDB_MODE", "offline")
            wandb.init(
                project=getattr(config, "wandb_project", "biai"),
                name=getattr(config, "wandb_run", "bert4-pretrain"),
                config={
                    "learning_rate": config.lr,
                    "batch_size": config.batch_size,
                    "epochs": config.epochs,
                    "device": str(self.device),
                    "loss_weights": self.loss_weights,
                    "tasks": self.enabled_tasks,
                },
            )
            self.wandb = wandb
        else:
            os.environ["WANDB_MODE"] = "disabled"
            self.wandb = None

        self.collates = {
            "mlm": MLMCollateFn(tokenizer, config.seq_len,
                                max_samples=getattr(config, "max_samples", 40),
                                train=True),
            "anp": ANPCollateFn(tokenizer, config.seq_len,
                                max_samples=getattr(config, "max_samples", 40),
                                train=True),
            "big": BIGCollateFn(tokenizer, config.seq_len,
                                max_samples=getattr(config, "max_samples", 40),
                                train=True),
            "gc": GCCollateFn(tokenizer, config.seq_len,
                              max_samples=getattr(config, "max_samples", 40),
                              train=True),
        }
        self.combined_collate = CombinedCollateFn(
            mlm_collate=self.collates["mlm"],
            anp_collate=self.collates["anp"],
            big_collate=self.collates["big"],
            gc_collate=self.collates["gc"],
        )
        self.best_loss = float("inf")
        self.model_save_path = config.checkpoint_save_path
        self.best_path = os.path.join(config.checkpoint_save_path, "bert-best")
        os.makedirs(config.checkpoint_save_path, exist_ok=True)

    # ------------------------------------------------------------------ #
    def train(self, train_dataset, val_dataset=None):
        if getattr(self.config, "use_scheduler", False):
            total_steps = math.ceil(
                len(train_dataset) * self.config.train_sample_ratio
                / self.config.batch_size
            ) * self.config.epochs
            self.scheduler = get_linear_schedule_with_warmup(
                self.optim,
                num_warmup_steps=int(0.3 * total_steps),
                num_training_steps=total_steps,
            )
        for epoch in range(self.config.epochs):
            torch.manual_seed(self.config.seed + epoch)
            np.random.seed(self.config.seed + epoch)
            random.seed(self.config.seed + epoch)

            train_loss = self._run_epoch(train_dataset, epoch, train=True)
            print(f"Epoch {epoch + 1}/{self.config.epochs} train loss: {train_loss:.4f}")

            if val_dataset is not None:
                val_loss = self._run_epoch(val_dataset, epoch, train=False)
                print(f"Epoch {epoch + 1}/{self.config.epochs} val   loss: {val_loss:.4f}")
                if self.wandb is not None:
                    self.wandb.log({"epoch": epoch + 1, "train_loss": train_loss,
                                    "val_loss": val_loss})
                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    self.model.save_pretrained(self.best_path)
                    print(f"Saved best model to {self.best_path}")
                # Snapshot every 5 epochs so intermediate checkpoints survive
                # later training (ablation-friendly).
                if (epoch + 1) % 5 == 0:
                    snap = os.path.join(self.model_save_path, f"bert-epoch-{epoch + 1}")
                    self.model.save_pretrained(snap)
                    print(f"Saved epoch snapshot to {snap}")
            else:
                if self.wandb is not None:
                    self.wandb.log({"epoch": epoch + 1, "train_loss": train_loss})

        if self.wandb is not None:
            self.wandb.finish()
        # Completion marker so external tooling (e.g. pipeline.py) can tell a
        # fully-finished run from a crashed one.
        with open(os.path.join(self.model_save_path, "train-done.json"), "w") as f:
            json.dump({"epochs": self.config.epochs, "best_loss": self.best_loss}, f)

    def _run_epoch(self, dataset, epoch, train=True):
        # Use a fixed validation sample/mask set so best-checkpoint selection
        # compares like with like. Training remains epoch-dependent.
        epoch_seed = self.config.seed + epoch if train else self.config.seed + 100_000
        torch.manual_seed(epoch_seed)
        np.random.seed(epoch_seed)
        random.seed(epoch_seed)
        if train:
            self.model.train()
        else:
            self.model.eval()
        loaders = self._make_loader(dataset, train)
        total_loss, total_batches = 0.0, 0
        phase = "train" if train else "valid"
        for loader in loaders:
            desc = (f"Epoch {epoch + 1}/{self.config.epochs} "
                    f"[{loader.dataset.task_type}] {phase}")
            for batch in make_progress(loader, desc):
                if batch["input_ids"].size(0) == 0:
                    continue
                loss = self._train_step(batch) if train else self._eval_step(batch)
                total_loss += loss
                total_batches += 1
        if self.scheduler is not None and train:
            self.scheduler.step()
        return total_loss / max(total_batches, 1)

    def _make_loader(self, dataset, train=True):
        ratio = (self.config.train_sample_ratio if train
                 else getattr(self.config, "val_sample_ratio", 1.0))
        if ratio < 1.0:
            n = max(1, int(len(dataset) * ratio))
            indices = random.sample(range(len(dataset)), n)
            dataset = Subset(dataset, indices)
        task_datasets = [TaskDataset(dataset, t) for t in self.enabled_tasks]
        loaders = []
        for td in task_datasets:
            workers = getattr(self.config, "num_workers", 0)
            loader_kwargs = {
                "num_workers": workers,
                "pin_memory": self.device.type == "cuda",
            }
            if workers > 0:
                loader_kwargs["prefetch_factor"] = getattr(
                    self.config, "prefetch_factor", 2)
            loaders.append(DataLoader(
                td,
                batch_size=self.config.batch_size,
                shuffle=train,
                collate_fn=self.combined_collate,
                drop_last=False,
                **loader_kwargs,
            ))
        return loaders

    def _task_step(self, task_name, batch, train):
        """One forward/backward for a single task batch."""
        input_ids = batch["input_ids"].to(self.device, non_blocking=True)
        token_type_ids = batch["token_type_ids"].to(
            self.device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(
            self.device, non_blocking=True)
        labels = batch["labels"].to(self.device, non_blocking=True)

        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }
        if task_name == "mlm":
            kwargs["mlm_labels"] = labels
        elif task_name == "anp":
            kwargs["anp_labels"] = labels
        elif task_name == "big":
            kwargs["big_labels"] = labels
        elif task_name == "gc":
            kwargs["gc_labels"] = labels

        if train:
            with torch.amp.autocast(
                    self.device.type, enabled=self.use_amp,
                    dtype=self.amp_dtype):
                out = self.model(**kwargs)
            loss = out["losses"][task_name] * self.loss_weights[task_name]
            self.optim.zero_grad(set_to_none=True)
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optim)
                self.scaler.update()
            else:
                loss.backward()
                self.optim.step()
        else:
            with torch.amp.autocast(
                    self.device.type, enabled=self.use_amp,
                    dtype=self.amp_dtype):
                out = self.model(**kwargs)
            loss = out["losses"][task_name] * self.loss_weights[task_name]
        return loss.item()

    def _train_step(self, batch):
        return self._task_step(batch["task_type"], batch, train=True)

    def _eval_step(self, batch):
        with torch.no_grad():
            return self._task_step(batch["task_type"], batch, train=False)


class BERTFinetuneTrainer:
    """Siamese fine-tuning of CFGFusionModel (CosineEmbeddingLoss)."""

    def __init__(self, model, config):
        self.config = config
        self.device = _resolve_device(config.device)
        _configure_cuda_backend(self.device)
        self.model = model.to(self.device)
        self.criterion = nn.CosineEmbeddingLoss(margin=getattr(config, "margin", 0.0))

        self.optim = _build_adam(self.model.parameters(), config, self.device)
        self.use_amp = getattr(config, "use_amp", True) and self.device.type == "cuda"
        self.amp_dtype = _resolve_amp_dtype(config, self.device)
        self.scaler = (torch.amp.GradScaler(
            "cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)
            if self.use_amp else None)
        # Gradient accumulation remains available for ablations; production
        # H100 runs execute the paper's logical batch directly.
        self.grad_accum = getattr(config, "grad_accum", 1)
        self.best_score = (-1.0, -1.0)
        anchor_pool = getattr(config, "val_anchor_pool", None)
        candidate_pool = getattr(config, "val_candidate_pool", None)
        self.val_anchor_keys = (load_function_keys(anchor_pool)
                                if anchor_pool else None)
        self.val_candidate_keys = (load_function_keys(candidate_pool)
                                   if candidate_pool else None)
        self.selection_metric = (
            "full_pool_mrr10"
            if self.val_anchor_keys is not None
            and self.val_candidate_keys is not None
            else "pair_accuracy"
        )
        self._loader_cache = {}
        os.makedirs(config.checkpoint_save_path, exist_ok=True)

    def _step_optimizer(self, gradient_scale=1.0):
        """Apply accumulated gradients and clear them for the next step."""
        if gradient_scale != 1.0:
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(gradient_scale)
        if self.use_amp:
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            self.optim.step()
        self.optim.zero_grad(set_to_none=True)

    def train(self, train_dataset, val_dataset=None):
        for epoch in range(self.config.epochs):
            torch.manual_seed(self.config.seed + epoch)
            np.random.seed(self.config.seed + epoch)
            random.seed(self.config.seed + epoch)

            train_loss, train_acc = self._run_epoch(train_dataset, epoch, train=True)
            print(f"Epoch {epoch + 1}/{self.config.epochs} "
                  f"train loss: {train_loss:.4f} acc: {train_acc:.4f}")
            if val_dataset is not None:
                val_loss, val_acc = self._run_epoch(val_dataset, epoch, train=False)
                print(f"Epoch {epoch + 1}/{self.config.epochs} "
                      f"val   loss: {val_loss:.4f} acc: {val_acc:.4f}")
                if (self.val_anchor_keys is not None
                        and self.val_candidate_keys is not None):
                    retrieval = evaluate_retrieval(
                        self.model, val_dataset, self.device,
                        self.val_anchor_keys, self.val_candidate_keys,
                        opt_level=getattr(self.config, "task1_opt", "").upper(),
                    )
                    score = (retrieval["mrr10"], retrieval["rank1"])
                    print(f"Epoch {epoch + 1}/{self.config.epochs} "
                          f"val retrieval MRR10: {score[0]:.4f} "
                          f"Rank1: {score[1]:.4f} "
                          f"({retrieval['anchors']}x{retrieval['candidates']})")
                else:
                    # Kept for small synthetic smoke tests. The real Task 1
                    # entry point always supplies full validation pools.
                    score = (val_acc, 0.0)
                if score > self.best_score:
                    self.best_score = score
                    path = os.path.join(self.config.checkpoint_save_path,
                                        "CFGFusion-best.pth")
                    torch.save(self.model.state_dict(), path)
                    print(f"Saved best model to {path}")
        # Completion marker (crashed runs must not be mistaken for done).
        with open(os.path.join(self.config.checkpoint_save_path, "train-done.json"), "w") as f:
            json.dump({
                "epochs": self.config.epochs,
                "selection_metric": self.selection_metric,
                "best_mrr10": self.best_score[0],
                "best_rank1": self.best_score[1],
            }, f)

    def _pack_by_budget(self, a_ids, a_adj, t_ids, t_adj, labels, budget=900):
        """Split a logical batch by total native nodes without changing loss."""
        groups = []
        current = ([], [], [], [], [])
        current_nodes = 0
        for i in range(len(a_ids)):
            pair_nodes = a_ids[i].shape[0] + t_ids[i].shape[0]
            if current[0] and current_nodes + pair_nodes > budget:
                groups.append(tuple(current))
                current = ([], [], [], [], [])
                current_nodes = 0
            current[0].append(a_ids[i])
            current[1].append(a_adj[i])
            current[2].append(t_ids[i])
            current[3].append(t_adj[i])
            current[4].append(labels[i])
            current_nodes += pair_nodes
            if pair_nodes >= budget:
                groups.append(tuple(current))
                current = ([], [], [], [], [])
                current_nodes = 0
        if current[0]:
            groups.append(tuple(current))
        return groups

    def _loader(self, dataset, epoch, train):
        """Build once so worker processes and their dataset caches persist."""
        key = (id(dataset), train)
        loader = self._loader_cache.get(key)
        if loader is not None:
            if hasattr(loader.batch_sampler, "set_epoch"):
                loader.batch_sampler.set_epoch(epoch)
            return loader

        workers = getattr(self.config, "num_workers", 0)
        kwargs = {
            "num_workers": workers,
            "collate_fn": sparse_pair_collate_fn,
            "pin_memory": self.device.type == "cuda",
        }
        if workers > 0:
            kwargs["prefetch_factor"] = getattr(
                self.config, "prefetch_factor", 2)
            kwargs["persistent_workers"] = True

        if train and getattr(self.config, "use_bucketing", True) \
                and hasattr(dataset, "graph_sizes"):
            loader = DataLoader(
                dataset,
                batch_sampler=WorkloadBatchSampler(
                    dataset.graph_sizes(), self.config.batch_size,
                    shuffle=True, seed=self.config.seed,
                    shapes=(dataset.graph_shapes()
                            if hasattr(dataset, "graph_shapes") else None)),
                **kwargs,
            )
        else:
            loader = DataLoader(
                dataset,
                batch_size=self.config.batch_size,
                shuffle=train,
                drop_last=False,
                **kwargs,
            )
        self._loader_cache[key] = loader
        if hasattr(loader.batch_sampler, "set_epoch"):
            loader.batch_sampler.set_epoch(epoch)
        return loader

    def _run_epoch(self, dataset, epoch, train=True):
        loader = self._loader(dataset, epoch, train)
        total_loss, correct, total = 0.0, 0, 0
        accum = self.grad_accum if train else 1
        if train:
            self.model.train()
            self.optim.zero_grad(set_to_none=True)
        else:
            self.model.eval()
        n_backward = 0
        budget = getattr(self.config, "node_budget", 900)

        data_seconds = compute_seconds = 0.0
        window_data = window_compute = 0.0
        window_pairs = window_nodes = window_groups = window_batches = 0
        timing_interval = getattr(self.config, "timing_interval", 500)
        step = 0
        phase = "train" if train else "valid"
        for batch in make_progress(
                loader, f"Epoch {epoch + 1}/{self.config.epochs} {phase}"):
            wait_started = time.perf_counter()
            waited = time.perf_counter() - wait_started
            data_seconds += waited
            window_data += waited
            compute_started = time.perf_counter()
            a_ids, a_adj, t_ids, t_adj, labels = batch
            if len(labels) == 0:
                continue
            batch_nodes = sum(ids.shape[0] for ids in a_ids) + sum(
                ids.shape[0] for ids in t_ids)
            a_ids = [ids.to(self.device, non_blocking=True) for ids in a_ids]
            t_ids = [ids.to(self.device, non_blocking=True) for ids in t_ids]
            labels = labels.to(self.device, non_blocking=True)
            groups = self._pack_by_budget(
                a_ids, a_adj, t_ids, t_adj, labels, budget)
            n_total = labels.size(0)
            batch_loss = 0.0
            batch_cosines = []
            for a_g, a_adj_g, t_g, t_adj_g, lab_g in groups:
                lab_g = torch.stack(lab_g).to(self.device)
                n_g = lab_g.size(0)
                with torch.set_grad_enabled(train):
                    with torch.amp.autocast(
                            self.device.type, enabled=self.use_amp,
                            dtype=self.amp_dtype):
                        # One BERT launch covers both siamese sides while the
                        # loss and optimizer still see the paper's batch.
                        embeddings = self.model(
                            a_g + t_g, a_adj_g + t_adj_g)
                        a_emb_g = embeddings[:n_g]
                        t_emb_g = embeddings[n_g:]
                        raw_loss = self.criterion(
                            a_emb_g, t_emb_g, lab_g.float())
                        backward_loss = raw_loss * (n_g / n_total) / accum
                if train:
                    if self.use_amp:
                        self.scaler.scale(backward_loss).backward()
                    else:
                        backward_loss.backward()
                batch_loss += raw_loss.detach().item() * n_g / n_total
                batch_cosines.append(F.cosine_similarity(
                    a_emb_g.detach(), t_emb_g.detach(), dim=1))
            n_backward += 1
            if train and n_backward % accum == 0:
                self._step_optimizer()
            total_loss += batch_loss * n_total
            with torch.no_grad():
                cosine = torch.cat(batch_cosines, dim=0)
                prediction = torch.where(cosine > 0, 1.0, -1.0)
                correct += (prediction == labels).sum().item()
                total += labels.size(0)

            computed = time.perf_counter() - compute_started
            compute_seconds += computed
            window_compute += computed
            window_pairs += n_total
            window_nodes += batch_nodes
            window_groups += len(groups)
            window_batches += 1
            step += 1
            if timing_interval and step % timing_interval == 0:
                self._print_timing(
                    epoch, train, step, window_data, window_compute,
                    window_pairs, window_nodes, window_groups, window_batches)
                window_data = window_compute = 0.0
                window_pairs = window_nodes = window_groups = window_batches = 0

        tail = n_backward % accum
        if train and tail:
            self._step_optimizer(gradient_scale=accum / tail)
        if window_pairs:
            self._print_timing(
                epoch, train, step, window_data, window_compute,
                window_pairs, window_nodes, window_groups, window_batches)
        elapsed = data_seconds + compute_seconds
        if elapsed:
            print(
                f"[throughput] {'train' if train else 'valid'} epoch={epoch + 1} "
                f"loader_wait={100.0 * data_seconds / elapsed:.1f}% "
                f"pairs/s={total / elapsed:.2f}",
                flush=True,
            )
        return total_loss / max(total, 1), correct / max(total, 1)

    @staticmethod
    def _print_timing(epoch, train, step, data_seconds, compute_seconds,
                      pairs, nodes, groups, batches):
        elapsed = data_seconds + compute_seconds
        if not elapsed:
            return
        phase = "train" if train else "valid"
        print(
            f"[throughput] {phase} epoch={epoch + 1} step={step} "
            f"loader_wait={100.0 * data_seconds / elapsed:.1f}% "
            f"pairs/s={pairs / elapsed:.2f} nodes/s={nodes / elapsed:.0f} "
            f"groups/batch={groups / max(batches, 1):.2f}",
            flush=True,
        )
