# Data and model availability

Downloadable assets, their compressed sizes, and their compressed/uncompressed SHA-256 hashes are in [`artifacts/manifest.json`](../artifacts/manifest.json). The downloader verifies bytes before installing them. Large files are hosted on Figshare (DOI [10.6084/m9.figshare.35263645](https://doi.org/10.6084/m9.figshare.35263645)), not in Git.

| Artifact | Available evidence | Weight availability |
|---|---|---|
| Raw train/validation/test corpus | Complete JSONL split archive | `ipc-data.tar.gz` |
| Compact IA joint, BPE joint, IPC-only, alignment-only | Three-seed reference metrics and predictions | 12 evaluation-only checkpoints |
| Final CodeBERT IPC-only/joint, UniXcoder IPC-only/joint | All 12 final original-sample runs and full-test predictions; coefficients and selected configs | 12 final 9,762-update evaluation checkpoints (added 2026-11-15) |
| Assembly-only reference | Three-seed predictions and metrics | Checkpoints not retained; training recipe supplied |
| Mixed-view training | Three-seed metrics | Checkpoints and per-function outputs not retained; retraining recipe supplied |

The public pretrained initializations remain available from their original providers and are pinned by commit in this package. They are separate from task-adapted final weights. All final compact and pretrained comparison checkpoints are downloadable; the complete training code and data also support fresh retraining.

Released checkpoints omit optimizer state, sampler position, and RNG state, so they cannot be used to resume training.

All reported full-test predictions and fixed Ridge readouts are tracked in Git, so verifying the reported metrics does not require downloading model weights.
