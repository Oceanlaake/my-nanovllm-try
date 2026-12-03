#!/usr/bin/env bash
# Baseline matrix for the original scheduler: 4 workloads x {full KV, squeezed KV}.
# Run from anywhere with the nano-vllm env active. Takes roughly 10-15 min on an RTX 4060 Laptop.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HOME="${HF_HOME:-/home/dev/huggingface/.cache}"
export HF_HUB_OFFLINE=1

TIGHT=${TIGHT:-48}   # squeezed KV: fewer blocks than the shared prefixes need (8 x 4 = 32) plus working set
RUN="python -I cachebench/run.py"

for NB in 0 "$TIGHT"; do
    $RUN --workload random    --num-blocks "$NB"
    $RUN --workload shared    --num-blocks "$NB" --zipf 0
    $RUN --workload shared    --num-blocks "$NB" --zipf 1.0
    $RUN --workload multiturn --num-blocks "$NB"
done

python cachebench/summarize.py | tee cachebench/results/baseline.md
