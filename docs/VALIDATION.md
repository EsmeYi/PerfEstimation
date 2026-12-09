# Validation record

Completed checks for this snapshot:

- Recomputed 53 prediction files using a dependency-free metric implementation: original 2,000-function controlled comparisons, 21 full-test model/seed evaluations, feature references and the assembly-only reference.
- Verified identical function IDs and IPC labels across the model comparisons.
- Recomputed full-test and training-overlap-filtered R²/MAE/Spearman at all thresholds .8/.9/.95, matching recorded aggregates to 1e-9.
- Original 2,000 predictions exactly replayed during all 21 expanded GPU evaluations (maximum absolute transformed-prediction difference 0).
- All 21 GPU evaluations completed successfully: compact models on A100/PyTorch 2.5.1; final pretrained models on GH200/PyTorch 2.9.1.
- Same-A100 float32 inference timing completed for three source architectures, with synchronization, explicit warmups/repetitions and allocated-memory records.
- Tokenizer normalization and complete prefix-retrieval logic checked, including exhaustive small-universe retrieval cases.
- Re-running `llvm-mca` 18.1.8 (Skylake, 100 iterations) on the stored assembly of 2,346 self-contained test functions reproduced all stored IPC labels and total cycles (`results/supplement/label_recheck.jsonl`).

Local CPU smoke checks also passed: 14 tokenizer regression cases, the compact encoder forward pass/parameter count, and frozen vocabulary/probe identities. Offline native CodeBERT/UniXcoder tokenizers match their archived token IDs. A two-example IA frozen-model CPU replay agreed within 3e-7 in transformed predictions. Seven unit tests cover metric conventions and archive-installation guards.

The repository CI verifies package integrity, standard-library metric behavior, archive installation guards, syntax, and the full offline result reconstruction. It does not claim new full GPU retraining or universal hardware portability.

Fixed-model GPU replay and fresh retraining are different checks. All 12 final pretrained source-evaluation exports were retrieved on 2026-11-15; their compressed and decompressed SHA-256 hashes were verified. The server export recorded exact tensor equality after save/load. Two-example CPU prediction replays for final CodeBERT joint and UniXcoder joint seed 42 agreed with archived transformed predictions within 3.4e-7 and 1.7e-8 respectively; details are in `provenance/pretrained_cpu_smoke_20261115.json`. Mixed-view results are metric-level aggregates, not reconstructed per-function predictions.
