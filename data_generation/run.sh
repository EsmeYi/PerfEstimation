#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export LLVM_BIN=/usr/lib/llvm-18/bin

echo "Start: $(date)"

nohup python3 "${SCRIPT_DIR}/generate_triplets.py" \
    --bench      "${SCRIPT_DIR}/AnghaBench" \
    --output     "${SCRIPT_DIR}/triplets.jsonl" \
    --workers    "$(nproc)" \
    --mcpu       skylake \
    --opt-levels O2 O3 \
    --resume \
    > "${SCRIPT_DIR}/generate.log" 2>&1 &

echo "PID: $!  — tail -f ${SCRIPT_DIR}/generate.log"