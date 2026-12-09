# Source-Level Static Performance Estimation through Assembly-Supervised Learning

Replication package for the paper. During training, paired assembly and static IPC labels supervise a source-code encoder; at prediction time, only the source is needed. The package covers a compact Transformer, CodeBERT, and UniXcoder, each trained IPC-only and jointly with assembly.

![Overview of the approach](docs/figures/overview.png)

## Reproduce the reported numbers (no GPU)

Python 3.11+ and the standard library only:

```bash
git clone https://github.com/EsmeYi/PerfEstimation.git
cd PerfEstimation
python3 tools/verify_package.py
python3 tools/reproduce_results.py
```

This recomputes R², IPC MAE, and Spearman ρ from the 53 archived prediction files and writes `generated/tables.md`.

R² on log(1+IPC), mean ± SD over seeds 42/43/44:

| Encoder / supervision | All 17,301 test functions | Filtered 12,600 |
|---|---:|---:|
| Compact / IPC-only | .5932 ± .0085 | .4934 ± .0075 |
| Compact / joint (IA) | .7588 ± .0004 | .6605 ± .0019 |
| CodeBERT / IPC-only | .8895 ± .0031 | .8276 ± .0045 |
| CodeBERT / joint | .8999 ± .0023 | .8434 ± .0031 |
| UniXcoder / IPC-only | .9091 ± .0030 | .8576 ± .0048 |
| UniXcoder / joint | .9137 ± .0008 | .8656 ± .0013 |

The filtered subset removes test functions whose normalized token 5-gram Jaccard similarity to any training function is ≥ 0.9.

## Evaluate a released model

Checkpoints and the corpus are on [Figshare](https://doi.org/10.6084/m9.figshare.35263645) (6 GB); the download script checks them against [`artifacts/manifest.json`](artifacts/manifest.json).

```bash
python3 tools/download_artifacts.py --group data
python3 tools/download_artifacts.py --model compact_ia_joint --seed 42
python -m pip install -r environment/requirements-training.txt
python tools/evaluate.py --model compact_ia_joint --seed 42 --scope full
```

## Retrain

```bash
python tools/build_caches.py
python tools/run_experiment.py joint --model IA --seed 42
python tools/prepare_pretrained.py
python tools/run_experiment.py pretrained --index 0
```

All runs use 9,762 updates, batch size 256, and seeds 42/43/44. See [REPRODUCING.md](docs/REPRODUCING.md) for all experiments, rebuilding the corpus from AnghaBench, the label recheck, and the inference benchmark.

## Contents

| Path | Contents |
|---|---|
| `data/`, `data_generation/` | Tokenizers, split IDs, Ridge sample; corpus construction and labeling |
| `experiments/`, `tools/` | Training code; evaluation, reproduction, and download scripts |
| `results/` | Per-function predictions, metrics, overlap masks, inference measurements |
| `configs/`, `environment/`, `provenance/` | Frozen settings, dependency pins, hashes |

The label is `llvm-mca` 18.1.8 static IPC (Skylake, 100 iterations), not measured runtime. [RESULT_MAP.md](docs/RESULT_MAP.md) links each table in the paper to its files; data and model terms are in [DATA_AND_LICENSING.md](docs/DATA_AND_LICENSING.md).
