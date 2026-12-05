#!/usr/bin/env bash
# Online (Poisson-arrival) baseline for the original scheduler, with block traces for cachebench/sim.
# Run from anywhere with the nano-vllm env active. Roughly 20-25 min on an RTX 4060 Laptop.
#
# Offline capacity from the 12-03 baseline: shared ~7-8 req/s with all KV, ~4 req/s at 48 blocks,
# so rates 2..8 go from light load to overload. multiturn --rate is conversation starts/s,
# with a mean 2 s user think time between turns.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HOME="${HF_HOME:-/home/dev/huggingface/.cache}"
export HF_HUB_OFFLINE=1

TIGHT=${TIGHT:-48}
RATES=${RATES:-"2 4 6 8"}
RUN="python -I cachebench/run.py --trace auto"

for NB in 0 "$TIGHT"; do
    for R in $RATES; do
        $RUN --workload shared --zipf 0   --num-blocks "$NB" --rate "$R"
        $RUN --workload shared --zipf 1.0 --num-blocks "$NB" --rate "$R"
    done
    $RUN --workload multiturn --num-blocks "$NB" --rate 1 --think 2
    $RUN --workload multiturn --num-blocks "$NB" --rate 4 --think 2
done
$RUN --workload random --rate 4
$RUN --workload random --rate 8

python cachebench/summarize.py "" "*_r*" | tee cachebench/results/poisson.md
(cd cachebench/sim && make -s && ./sim ../traces/*_r*.trace) | tee cachebench/results/poisson_sim.csv
