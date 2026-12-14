# Data and licenses

The corpus contains C functions from AnghaBench (Da Silva et al., CGO 2021), their compiled x86-64 assembly, and static IPC labels from `llvm-mca` 18.1.8 (Skylake, 100 iterations). It has 309,913 training, 17,150 validation, and 17,301 test functions. `data_generation/` contains the script that built it.

The C functions come from many open-source projects and keep their original licenses.

CodeBERT and UniXcoder are Microsoft models under their own terms. Their configs and tokenizers are in `data/pretrained_metadata/`.

No license has been chosen yet for the code in this repository.
