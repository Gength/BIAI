"""Dataset preparation following the Order-Matters paper (Table 1).

Data: gcc-compiled binaries from Dataset-1, architectures {x64, arm64},
optimization levels {O0, O1, O2, O3} (paper Task 2 uses O0-O3; Task 1 uses
O2/O3 cross-platform pairs). Os and clang are excluded, matching the paper
("we choose x86-64 and ARM as the two platforms, and compile on gcc").

Outputs (in the configured cluster workspace outputs directory):
- baseline-{train,val,test}.jsonl      : all functions (pretraining + finetune)
- {split}-function-idx-mapping.pkl     : key -> line number
- task1-o{2,3}-{split}-function_pool.csv : cross-platform (x64<->arm64)
                                          same-function pairs, label 1/0
- task2-{x64,arm64}-{split}-functions.pkl : function lists for O0-O3
                                          classification (paper reports the
                                          two platforms separately)
- baseline-vocab.txt                   : token vocab (built from the JSONL)
"""
import argparse
import json
import os
import pickle
import random
import re
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict

import pandas as pd
from sklearn.model_selection import train_test_split

from models.tokenizer import AsmTokenizer
from paths import BASELINE_DIR, OUTPUT_DIR, RAW_DATASET_DIR

DATASET_DIR = RAW_DATASET_DIR

ARCHS = ["x64", "arm64"]
OPTS = ["O0", "O1", "O2", "O3"]
SPLITS = ("train", "val", "test")
SPLIT_WORKERS = 8

# One tokenizer is initialized per JSONL worker instead of once per binary.
_SHARD_TOKENIZER = None


def binary_target(file_name):
    """Executable/library identity after the compiler metadata prefix."""
    if "_" not in file_name:
        raise ValueError(f"unexpected Dataset-1 binary name: {file_name!r}")
    return file_name.split("_", 1)[1]


def build_binary_project_map(dataset_dir=DATASET_DIR):
    """Map each flattened binary name back to its source project directory."""
    mapping = {}
    for project in sorted(os.listdir(dataset_dir)):
        project_dir = os.path.join(dataset_dir, project)
        if not os.path.isdir(project_dir) or project == "z3":
            continue
        for binary_name in sorted(os.listdir(project_dir)):
            previous = mapping.get(binary_name)
            if previous is not None and previous != project:
                raise ValueError(
                    f"binary name {binary_name!r} occurs in both "
                    f"{previous!r} and {project!r}; flattened baseline names "
                    "are ambiguous"
                )
            mapping[binary_name] = project
    return mapping


def parse_bin_info(file_name, project=None):
    """Extract (project, compiler, version, opt, arch, file_name) from a pkl name."""
    parts = re.split(r"[-_]", file_name)
    project = project or parts[-1]
    compiler = next((c for c in ["gcc", "clang"] if c in parts), "unknown")
    raw_version = next((v for v in parts if re.fullmatch(r"\d+(\.\d+)?", v)), None)
    version = str(float(raw_version)) if raw_version is not None else "unknown"
    opt = next((o for o in ["O0", "O1", "O2", "O3", "Os"] if o in parts), "unknown")
    arch = next((a for a in ["x86", "x64", "arm32", "arm64", "mips32", "mips64"]
                 if a in parts), "unknown")
    return project, compiler, version, opt, arch, file_name


def _collect_file_function_names(task):
    """Load one baseline pickle and return its sorted function names."""
    _, file_path = task
    try:
        with open(file_path, "rb") as fh:
            data = pickle.load(fh)
    except Exception:
        return None
    return sorted(data.keys())


def collect_functions(workers=SPLIT_WORKERS):
    """Collect all functions with their (project, compiler, version, opt, arch)."""
    project_by_binary = build_binary_project_map()
    tasks = []
    for f in sorted(os.listdir(BASELINE_DIR)):
        if not (f.endswith(".pkl") and f.startswith("output_")):
            continue
        file_name = f.replace("output_", "").replace(".pkl", "")
        if file_name not in project_by_binary:
            raise ValueError(f"cannot resolve source project for {file_name!r}")
        project, compiler, version, opt, arch, _ = parse_bin_info(
            file_name, project=project_by_binary[file_name])
        if compiler != "gcc" or arch not in ARCHS or opt not in OPTS:
            continue  # paper: gcc, x86-64/ARM, O0-O3
        tasks.append(((file_name, project, compiler, version, opt, arch),
                      os.path.join(BASELINE_DIR, f)))

    function_list = []  # (function_name, project, compiler, version, opt, arch, file_name)
    task_args = [(metadata[0], file_path) for metadata, file_path in tasks]
    if workers == 1:
        names_iter = map(_collect_file_function_names, task_args)
        for (metadata, _), function_names in zip(tasks, names_iter):
            if function_names is None:
                continue
            for func_name in function_names:
                function_list.append((func_name, *metadata[1:], metadata[0]))
        return function_list

    with ProcessPoolExecutor(max_workers=workers) as executor:
        names_iter = executor.map(_collect_file_function_names, task_args,
                                  chunksize=1)
        for (metadata, _), function_names in zip(tasks, names_iter):
            if function_names is None:
                continue
            for func_name in function_names:
                function_list.append((func_name, *metadata[1:], metadata[0]))
    return function_list


def group_split(functions, test_size=0.1, val_size=0.1, seed=42):
    """Group-level split: same-source functions (same project+name) stay together."""
    groups = defaultdict(list)
    for fn in functions:
        groups[(fn[0], fn[1])].append(fn)  # (function_name, project)

    group_keys = sorted(groups.keys())
    random.seed(seed)
    train_val, test = train_test_split(group_keys, test_size=test_size,
                                       random_state=seed)
    train, val = train_test_split(train_val, test_size=val_size / (1 - test_size),
                                  random_state=seed)
    splits = {"train": [], "val": [], "test": []}
    for split, keys in zip(splits, [train, val, test]):
        for k in keys:
            splits[split].extend(groups[k])
    return splits


def _init_shard_worker():
    """Initialize one tokenizer per serialization worker process."""
    global _SHARD_TOKENIZER
    _SHARD_TOKENIZER = AsmTokenizer()


def _serialize_binary_shard(task):
    """Serialize one binary into temporary split shards.

    A binary is unpickled once even when its functions belong to several
    splits.  The parent merges shards in the original per-split order, which
    keeps line indices and train-only vocab ordering deterministic.
    """
    task_index, file_name, split_functions, shard_dir = task
    with open(os.path.join(BASELINE_DIR, f"output_{file_name}.pkl"), "rb") as fh:
        binary_data = pickle.load(fh)

    tokenizer = _SHARD_TOKENIZER or AsmTokenizer()
    seen_vocab_tokens = set(tokenizer.vocab)
    vocab_tokens = []
    shard_paths = {}
    counts = {}

    for split in SPLITS:
        funcs = split_functions.get(split, ())
        if not funcs:
            continue
        shard_path = os.path.join(
            shard_dir, f"shard-{task_index:04d}-{split}.jsonl")
        count = 0
        with open(shard_path, "w", encoding="utf-8", buffering=1024 * 1024) as out_file:
            for (func_name, project, compiler, version, opt, arch,
                 fname) in funcs:
                function_data = binary_data[func_name]
                addr_to_idx = function_data["addr_to_idx"]
                block_addr = sorted(addr_to_idx, key=addr_to_idx.get)
                instruction_blocks = [
                    " ".join(function_data[a]) for a in block_addr
                ]
                adj = function_data["adjacency_matrix"]
                output_obj = {
                    "instruction_blocks": instruction_blocks,
                    "adjacency_matrix": {
                        "row": adj.row.tolist(),
                        "col": adj.col.tolist(),
                        "data": adj.data.tolist(),
                        "shape": adj.shape,
                    },
                    "opt": opt,
                    "arch": arch,
                }
                out_file.write(json.dumps(output_obj) + "\n")
                count += 1

                # The block text is already in memory.  Discover vocab here so
                # the parent does not need to rescan the generated train JSONL.
                if split == "train":
                    for block in instruction_blocks:
                        for token in tokenizer._tokenize(block):
                            if token not in seen_vocab_tokens:
                                seen_vocab_tokens.add(token)
                                vocab_tokens.append(token)

        shard_paths[split] = shard_path
        counts[split] = count

    return {
        "file_name": file_name,
        "shard_paths": shard_paths,
        "counts": counts,
        "vocab_tokens": vocab_tokens,
    }


def _extend_vocab_tokens(tokenizer, tokens):
    """Add already-tokenized tokens using AsmTokenizer's normal ID order."""
    for token in tokens:
        if token in tokenizer.vocab:
            continue
        if len(tokenizer.vocab) >= tokenizer.max_vocab_size:
            return
        idx = len(tokenizer.vocab)
        tokenizer.vocab[token] = idx
        tokenizer.ids_to_tokens[idx] = token


def generate_jsonl(splits, workers=SPLIT_WORKERS):
    """Write per-function JSONL + mappings using parallel binary shards."""
    by_file = {split: defaultdict(list) for split in SPLITS}
    for split in SPLITS:
        for fn in splits[split]:
            by_file[split][fn[6]].append(fn)

    # Keep the old per-split insertion order for final merging.  Worker task
    # order is independent and sorted because only the merge order affects
    # line indices.
    file_orders = {
        split: list(by_file[split].keys()) for split in SPLITS
    }
    all_file_names = sorted({
        file_name
        for split in SPLITS
        for file_name in by_file[split]
    })

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory(
            dir=OUTPUT_DIR, prefix=".split-shards-") as shard_dir:
        tasks = [
            (
                index,
                file_name,
                {split: by_file[split].get(file_name, []) for split in SPLITS},
                shard_dir,
            )
            for index, file_name in enumerate(all_file_names)
        ]
        results = {}
        with ProcessPoolExecutor(
                max_workers=workers, initializer=_init_shard_worker) as executor:
            for done, result in enumerate(
                    executor.map(_serialize_binary_shard, tasks, chunksize=1),
                    start=1):
                results[result["file_name"]] = result
                if done == len(tasks) or done % 100 == 0:
                    print(f"[split] serialized {done}/{len(tasks)} binaries",
                          flush=True)

        tokenizer = AsmTokenizer()
        for split in SPLITS:
            function_name_idx_map = {}
            count = 0
            output_path = os.path.join(OUTPUT_DIR, f"baseline-{split}.jsonl")
            with open(output_path, "wb", buffering=1024 * 1024) as out_file:
                for file_name in file_orders[split]:
                    result = results[file_name]
                    expected = len(by_file[split][file_name])
                    if result["counts"].get(split, 0) != expected:
                        raise RuntimeError(
                            f"shard count mismatch for {file_name} {split}: "
                            f"{result['counts'].get(split, 0)} != {expected}"
                        )
                    with open(result["shard_paths"][split], "rb") as shard:
                        shutil.copyfileobj(shard, out_file, length=1024 * 1024)
                    for (func_name, project, compiler, version, opt, arch,
                         fname) in by_file[split][file_name]:
                        key = (func_name, compiler, version, opt, arch, file_name)
                        function_name_idx_map[key] = count
                        count += 1
                    if split == "train":
                        _extend_vocab_tokens(tokenizer,
                                             result["vocab_tokens"])

            with open(os.path.join(
                    OUTPUT_DIR, f"{split}-function-idx-mapping.pkl"), "wb") as fh:
                pickle.dump(function_name_idx_map, fh)
            print(f"{split}: {count} functions -> {output_path}")

        tokenizer.save_vocab(os.path.join(OUTPUT_DIR, "baseline-vocab.txt"))
        print(f"Vocab size: {len(tokenizer.vocab)}")


def generate_task1_pools(splits, seed=42):
    """Task 1: cross-platform (x64 <-> arm64) same-function pairs, per opt."""
    rng = random.Random(seed)
    for opt_level in ["O2", "O3"]:
        for split, functions in splits.items():
            # anchor = x64, target = arm64 (same function name & project, same opt)
            by_name = defaultdict(lambda: {"x64": [], "arm64": []})
            for (func_name, project, compiler, version, opt, arch,
                 file_name) in functions:
                if opt == opt_level:
                    # A symbol such as `main` can refer to unrelated source in
                    # two executables from the same top-level project. Pair
                    # only matching symbol + binary target; compiler versions
                    # and architectures remain the varying dimensions.
                    by_name[(func_name, binary_target(file_name))][arch].append(
                        (version, file_name))
            pairs = []
            arm64_keys = [k for k, value in by_name.items()
                          if value["arm64"]]
            arm64_key_indices = {
                key: index for index, key in enumerate(arm64_keys)
            }
            for (func_name, target_name), groups in by_name.items():
                x64_list, arm64_list = groups["x64"], groups["arm64"]
                if not x64_list or not arm64_list:
                    continue
                # Positive pairs: every x64/ARM64 compiler-version combination
                # compiled from the same symbol in the same binary target.
                pos = []
                for a in x64_list:
                    for b in arm64_list:
                        pos.append((a, b))
                for (a_ver, a_file), (b_ver, b_file) in pos:
                    pairs.append({
                        "anchor_function_file": a_file,
                        "anchor_function_name": func_name,
                        "anchor_compiler": "gcc", "anchor_version": a_ver,
                        "anchor_opt": opt_level, "anchor_arch": "x64",
                        "target_function_file": b_file,
                        "target_function_name": func_name,
                        "target_compiler": "gcc", "target_version": b_ver,
                        "target_opt": opt_level, "target_arch": "arm64",
                        "label": 1,
                    })
                # Negative pairs: random different-name functions.  All
                # candidates are precomputed once; sampling indices avoids
                # rebuilding and shuffling a large list for every source.
                current_key = (func_name, target_name)
                current_index = arm64_key_indices[current_key]
                candidate_count = len(arm64_keys) - 1
                n_neg = min(len(pos), candidate_count)
                for sampled_index in rng.sample(range(candidate_count), n_neg):
                    if sampled_index >= current_index:
                        sampled_index += 1
                    other_key = arm64_keys[sampled_index]
                    other = by_name[other_key]
                    a = rng.choice(x64_list)
                    b = rng.choice(other["arm64"])
                    pairs.append({
                        "anchor_function_file": a[1],
                        "anchor_function_name": func_name,
                        "anchor_compiler": "gcc", "anchor_version": a[0],
                        "anchor_opt": opt_level, "anchor_arch": "x64",
                        "target_function_file": b[1],
                        "target_function_name": other_key[0],
                        "target_compiler": "gcc", "target_version": b[0],
                        "target_opt": opt_level, "target_arch": "arm64",
                        "label": 0,
                    })
            pd.DataFrame(pairs).to_csv(
                os.path.join(OUTPUT_DIR,
                             f"task1-{opt_level.lower()}-{split}-function_pool.csv"),
                index=False)
            print(f"task1-{opt_level.lower()}-{split}: {len(pairs)} pairs")


def generate_task2_splits(splits):
    """Task 2: per-platform function lists for O0-O3 classification."""
    for arch in ARCHS:
        for split, functions in splits.items():
            # 6-tuple keys, matching the JSONL idx mapping (no project).
            funcs = [(fn, cv, v, o, ar, fname)
                     for (fn, pr, cv, v, o, ar, fname) in functions
                     if ar == arch]
            with open(os.path.join(OUTPUT_DIR,
                                   f"task2-{arch}-{split}-functions.pkl"),
                      "wb") as fh:
                pickle.dump(funcs, fh)
            print(f"task2-{arch}-{split}: {len(funcs)} functions")


def build_vocab():
    """Build the token vocab from the train split JSONL."""
    from datasets import load_dataset
    tokenizer = AsmTokenizer()  # starts from the base special-token vocab
    dataset = load_dataset(
        "json",
        data_files=os.path.join(OUTPUT_DIR, "baseline-train.jsonl"),
        split="train",
        streaming=True,
    )
    for data in dataset:
        tokenizer.build_vocab(data["instruction_blocks"])
    tokenizer.save_vocab(os.path.join(OUTPUT_DIR, "baseline-vocab.txt"))
    print(f"Vocab size: {len(tokenizer.vocab)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build BIAI dataset artifacts")
    parser.add_argument(
        "--workers", type=int, default=SPLIT_WORKERS,
        help=f"parallel CPU workers for pickle/JSONL processing (default: {SPLIT_WORKERS})",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "binary-project-map.json"),
              "w", encoding="utf-8") as fh:
        json.dump(build_binary_project_map(), fh, indent=2, sort_keys=True)
    print(f"[split] using {args.workers} CPU workers", flush=True)
    functions = collect_functions(workers=args.workers)
    print(f"Collected {len(functions)} functions "
          f"({len(set((f[0], f[1]) for f in functions))} same-source groups)")
    splits = group_split(functions)
    generate_jsonl(splits, workers=args.workers)
    generate_task1_pools(splits)
    generate_task2_splits(splits)
