# Data and models

Large files are on Figshare ([10.6084/m9.figshare.35263645](https://doi.org/10.6084/m9.figshare.35263645)). [`artifacts/manifest.json`](../artifacts/manifest.json) lists each file and its size.

| What | Download |
|---|---|
| Corpus (train, validation, and test JSONL) | `ipc-data.tar.gz` |
| Compact models: IA joint, BPE joint, IPC-only, alignment-only (3 seeds each) | 12 checkpoints |
| CodeBERT and UniXcoder, IPC-only and joint (3 seeds each) | 12 checkpoints |
| Assembly-only reference | Not kept. Predictions and metrics are in `results/supplement/asm_only/`. |
| Mixed-view models | Not kept. Metrics are in `results/supplement/aug_runs/`. |

The checkpoints are for evaluation only. They do not include optimizer or random-number state.

All predictions and Ridge readouts are in Git, so you do not need the checkpoints to recompute the reported numbers.

CodeBERT and UniXcoder start from the public Microsoft checkpoints. `provenance/pretrained_initialization/` records the exact versions.
