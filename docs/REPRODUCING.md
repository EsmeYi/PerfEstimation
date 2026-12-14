# Reproducing the results

Run all commands from the repository root. New files go to `generated/`.

## 1. Recompute the reported numbers (no GPU)

```bash
python3 tools/reproduce_results.py
```

This needs only the Python standard library. It recomputes the metrics from the 53 saved prediction files and compares them with the stored results. Mixed-view results come from saved per-seed metrics, because those runs did not save per-function predictions.

To redraw the supervision figure:

```bash
python -m pip install -r environment/requirements-figures.txt
python tools/plot_ablation_predictions.py
```

## 2. Download data and models

```bash
python3 tools/download_artifacts.py --list
python3 tools/download_artifacts.py --group data
python3 tools/download_artifacts.py --group compact
```

The corpus unpacks to `data/raw/{train,val,test}.jsonl` (about 3 GB). The checkpoints are for evaluation only. See [ARTIFACTS.md](ARTIFACTS.md).

For GPU work, install PyTorch for your CUDA version, then:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-training.txt
python tools/smoke_check.py
```

We trained the compact models with PyTorch 2.5.1 on A100 GPUs, and the pretrained models with Python 3.13.5, PyTorch 2.9.1, and CUDA 12.9 on GH200 GPUs. `environment/` lists the exact package versions. Other versions may give slightly different numbers.

The raw files already contain source, assembly, and IPC, so nothing is compiled in these steps.

## 3. Evaluate a trained model

```bash
python tools/evaluate.py --model compact_ia_joint --seed 42 --scope original
python tools/evaluate.py --model compact_ia_joint --seed 42 --scope full
python tools/evaluate.py --model compact_ia_joint --seed 42 --scope filtered
```

`--scope original` uses the first 2,000 test functions, `full` uses all 17,301, and `filtered` uses the 12,600 functions left after overlap filtering. All three use the saved Ridge readout. Tokenized inputs are cached in `generated/full_cache/`. Add `--device cpu` to run on CPU, or `--limit 2` for a quick test.

Available models: `compact_ipc`, `compact_bpe_joint`, `compact_ia_joint`, `codebert_ipc`, `codebert_joint`, `unixcoder_ipc`, and `unixcoder_joint`. Download one with, for example, `python3 tools/download_artifacts.py --model unixcoder_joint --seed 42`.

`tools/evaluate_compact.py` also handles the alignment-only model. It needs the training caches:

```bash
python tools/build_caches.py
python tools/evaluate_compact.py --checkpoint checkpoints/alignment_only_seed42.pt --device cuda
```

## 4. Retrain the compact models

Use a fresh copy of the repository, without linked checkpoints.

```bash
python tools/build_caches.py
python tools/run_experiment.py joint --model IA --seed 42 --dry-run
python tools/run_experiment.py joint --model IA --seed 42
python tools/run_experiment.py joint --model BPE --seed 42
python tools/run_experiment.py source_only --seed 42
python tools/run_experiment.py alignment_only --seed 42
python tools/run_experiment.py asm_only --seed 42
python tools/run_experiment.py mixed_view --seed 42
python tools/run_experiment.py features
```

Repeat with seeds 43 and 44. IA and BPE use the target and loss weight selected on validation data. Mixed-view training replaces each source with its declaration-stripped version with probability 0.5.

The original seed-42 IA and BPE runs continued from their 2,000-step search checkpoints. A fresh run trains all 9,762 steps from scratch. The weights of the original assembly-only and mixed-view runs were not kept.

## 5. Retrain CodeBERT and UniXcoder

```bash
python tools/prepare_pretrained.py
```

This downloads the public models and tokenizes the data. It needs internet access and PyTorch 2.6 or later. Use `--tokenize-only` to skip the download. `provenance/pretrained_initialization/` records the exact model versions.

```bash
python tools/run_experiment.py pretrained --index 0 --dry-run
python tools/run_experiment.py pretrained --index 0
```

| Index | Encoder | Training | Seeds |
|---|---|---|---|
| 0–2 | CodeBERT | IPC-only | 42, 43, 44 |
| 3–5 | CodeBERT | Joint | 42, 43, 44 |
| 6–8 | UniXcoder | IPC-only | 42, 43, 44 |
| 9–11 | UniXcoder | Joint | 42, 43, 44 |

Each run uses 9,762 updates, batch size 256 (16 functions per step with gradient caching), and learning rate 5e-5. Joint runs add the IA assembly encoder and a 768-to-128 projection, with alignment weight γ = 0.03 for CodeBERT and 1/5.9905 for UniXcoder. Both parts are dropped at prediction time.

`experiments/pretrained_equal_steps/experiment.py` also contains the validation search. Run its stages in this order: `ipc_screen`, `ipc_rank`, `ipc_promote`, `ipc_select`, `joint_screen`, `joint_rank`, `joint_promote`, `joint_select`, `final`, `aggregate`.

## 6. Label recheck, overlap filter, and timing

```bash
python3 tools/recheck_labels.py
python tools/deduplicate.py --check
python tools/deduplicate.py --raw-dir data/raw --output generated/dedup
python tools/benchmark_inference.py --models compact_ia_joint
python tools/benchmark_inference.py
```

`recheck_labels.py` runs `llvm-mca` 18.1.8 (Skylake, 100 iterations) again on 2,346 test functions with self-contained assembly and compares the results with the stored labels. It needs the raw test split and `llvm-mca` on `PATH` or in `LLVM_BIN`.

`deduplicate.py` compares all 17,301 test functions with all 309,913 training functions using token 5-gram Jaccard similarity, at thresholds 0.8, 0.9, and 0.95. At 0.9, 12,600 test functions remain.

`benchmark_inference.py` times source encoding plus a linear readout on one GPU, in float32, with 512-token inputs, at batch sizes 1 and 16 (20 warmup runs, then 100 timed runs). Tokenization is timed separately. The second command needs the CodeBERT and UniXcoder checkpoints.

## 7. Rebuild the corpus from AnghaBench

You do not need this step to reproduce the results. `data_generation/generate_triplets.py` built the corpus, and `data_generation/run.sh` has the settings we used. We ran it on x86-64 Linux with LLVM 18.1.8. It needs Python with `tqdm`:

```bash
LLVM_BIN=/usr/lib/llvm-18/bin python data_generation/generate_triplets.py \
    --bench path/to/AnghaBench --output triplets.jsonl --mcpu skylake --opt-levels O2 O3 --workers 64
```

For each function, Clang emits LLVM IR with `-O2 -S -emit-llvm`, `llc -O2 -mcpu=skylake` turns the IR into assembly, and `llvm-mca -mcpu=skylake` analyzes the assembly. A function is kept only if all three steps succeed. The `-O3` IR is stored in the field `ir_O3` but is not used.

`build_splits()` in `experiments/source_ipc_baseline/archive/Experiment/prepare.py` then splits the data (set `IPC_TRIPLETS` to the generated file). The split of each function depends on the MD5 hash of its ID modulo 100: 0–4 go to test, 5–9 to validation, and 10–99 to training.
