# Manuscript-to-artifact map

| Manuscript evidence | Reference files | Reproduce |
|---|---|---|
| Table I, training settings | `configs/paper_protocol.json`, `results/joint/frozen_configs.json`, `experiments/pretrained_equal_steps_20261108/selected_*.json` | Inspect frozen configurations |
| Table II, full test partition and overlap-filtered subset | `results/expanded/*_seed*/test_predictions.csv`, `results/expanded/dedup_masks.json` | `python3 tools/reproduce_results.py` → `expanded` |
| Table III, supervision and assembly representation | `results/joint/`, `results/supervision/` | Same command → `original2000` |
| Table IV, feature and assembly-input references | `results/supplement/*_test_predictions.csv`, `results/supplement/asm_only/` | Same command → `feature_and_assembly_references` |
| Table V, complete and declaration-stripped inputs | `results/supplement/aug_runs/`, `results/supplement/speed_robustness.json` | Same command → `mixed_view` (per-seed metrics) |
| Table VI, inference latency, throughput, and memory | `results/expanded/efficiency_summary.json` | Inspect measurements; rerun `tools/benchmark_inference.py` on your GPU |
| Pretrained encoders on the original 2,000 test functions (text) | `results/pretrained/*_seed*/` | Same command → `original2000` |
| Spearman correlations (text) | `results/expanded/spearman_summary.json` | Same command → `expanded` |
| Matched-seed gains and threshold checks | `results/expanded/full_filtered_per_seed.csv` | Same command → `generated/expanded_per_seed.csv` |
| Label recheck on 2,346 test functions (Experimental Setup, Data) | `results/supplement/label_recheck.jsonl` | `python3 tools/recheck_labels.py` (needs raw data and `llvm-mca` 18.1.8) |
| Fig. 3, supervision prediction distributions | `results/supervision/`, `results/joint/` | `python tools/plot_ablation_predictions.py` |
| Tokenizer structure and coverage | `data/tokenizers/tokenizer_spec.json`, `provenance/*cache_manifest.json` | `tools/validate_tokenization.py`, `tools/build_caches.py` |
| Corpus construction and split rule (Experimental Setup, Data) | `data_generation/`, `prepare.py` `build_splits()` | See REPRODUCING.md, Section 8 |
| Dataset and label fingerprints | `provenance/raw_data_manifest.json`, `provenance/source_cache_manifest.json` | `tools/verify_package.py --raw-data` |
