#!/usr/bin/env bash
# GPU check of conversation-aware admission control: 3 configs, each against the original scheduler.
# Run from anywhere with the nano-vllm env active. 18 runs, roughly 25-30 min on an RTX 4060 Laptop.
#   A  back-to-back turns, 16 conversations   where the method should win
#   B  back-to-back turns, 64 conversations   same, sustained overload
#   C  2 s think time, 16 conversations       control: hit rate should rise, but throughput should drop
# Dry run without a GPU:  EXTRA=--cpu bash cachebench/run_conv.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HOME="${HF_HOME:-/home/dev/huggingface/.cache}"
export HF_HUB_OFFLINE=1

SEEDS=${SEEDS:-"0 1 2"}
OUT=cachebench/results/conv   # own directory: the 12-14 baselines are not overwritten
RUN="python -I cachebench/run.py ${EXTRA:-} --workload multiturn --num-blocks 48 --out-dir $OUT"

for S in $SEEDS; do
    for N in 0 8; do
        $RUN --seed "$S" --max-active-convs "$N" --rate 4 --think 0
        $RUN --seed "$S" --max-active-convs "$N" --rate 1 --think 0 --conversations 64
        $RUN --seed "$S" --max-active-convs "$N" --rate 4 --think 2
    done
done

python cachebench/summarize.py "$OUT" | tee "$OUT/conv.md"
