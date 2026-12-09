# Data lineage and attribution

The raw corpus contains AnghaBench-derived C functions, compiled assembly and recorded static IPC labels. The original partitions contain 309,913 training, 17,150 validation, and 17,301 test functions. The paper's numerical target is the LLVM-MCA 18.1.8 Skylake analysis result with 100 iterations. Raw-file hashes and cache provenance are retained, and `data_generation/` contains the script that built the corpus.

AnghaBench is described by Da Silva et al., *AnghaBench: A Suite with One Million Compilable C Benchmarks for Code-Size Reduction*, CGO 2021. Source functions originate in multiple upstream projects. This package does not replace their authorship or licensing terms, and no new license is assigned to third-party code or data.

CodeBERT and UniXcoder are upstream Microsoft pretrained models. Their original initialization commits, tokenizer metadata and configs are retained under `provenance/pretrained_initialization/` and `data/pretrained_metadata/`. Upstream model terms continue to apply. The downloader obtains initializations only through the explicit preparation command.

The current repository is an identified author replication snapshot. An author-owned-code redistribution license has not been selected on the author's behalf. Historical provenance paths may identify the original experimental machines; no anonymous-artifact claim is made.
