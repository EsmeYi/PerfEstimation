# Where each result comes from

`python3 tools/reproduce_results.py` recomputes all of these except the timing results.

| Result in the paper | Files |
|---|---|
| Training settings | `configs/paper_protocol.json`, `results/joint/frozen_configs.json`, `experiments/pretrained_equal_steps/selected_*.json` |
| Full test set and overlap-filtered subset | `results/expanded/*_seed*/test_predictions.csv`, `results/expanded/dedup_masks.json` |
| Supervision and assembly representation | `results/joint/`, `results/supervision/` |
| Feature and assembly-input baselines | `results/supplement/*_test_predictions.csv`, `results/supplement/asm_only/` |
| Complete vs. declaration-stripped inputs | `results/supplement/aug_runs/`, `results/supplement/speed_robustness.json` |
| Inference time and memory | `results/expanded/efficiency_summary.json` (rerun with `tools/benchmark_inference.py`) |
| Pretrained encoders on the first 2,000 test functions | `results/pretrained/*_seed*/` |
| Spearman ρ | `results/expanded/spearman_summary.json` |
| Per-seed gains | `results/expanded/full_filtered_per_seed.csv` |
| Label recheck on 2,346 functions | `results/supplement/label_recheck.jsonl` (rerun with `tools/recheck_labels.py`) |
| Supervision figure | `results/supervision/`, `results/joint/` (redraw with `tools/plot_ablation_predictions.py`) |
| Tokenizers | `data/tokenizers/tokenizer_spec.json`, `provenance/*cache_manifest.json` |
| Corpus and splits | `data_generation/`, `build_splits()` in `experiments/source_ipc_baseline/archive/Experiment/prepare.py` |
