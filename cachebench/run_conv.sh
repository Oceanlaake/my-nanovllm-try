#!/usr/bin/env bash
# GPU check of conversation-aware admission control: 3 configs, each against the original scheduler.
# Run from anywhere with the nano-vllm env active. 18 runs, roughly 30-40 min on an RTX 4060 Laptop.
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
RUN="python -I cachebench/run.py ${EXTRA:-} --workload multiturn --num-blocks 48 --warmup-s 15 --out-dir $OUT"

# Every run is a new process, so every run warms the GPU up first (--warmup-s, not measured).
# The order of N alternates between seeds, so leftover heat or cold does not always favour one side.
ORDER="0 8"
for S in $SEEDS; do
    for N in $ORDER; do
        $RUN --seed "$S" --max-active-convs "$N" --rate 4 --think 0
        $RUN --seed "$S" --max-active-convs "$N" --rate 1 --think 0 --conversations 64
        $RUN --seed "$S" --max-active-convs "$N" --rate 4 --think 2
    done
    [ "$ORDER" = "0 8" ] && ORDER="8 0" || ORDER="0 8"
done

python cachebench/summarize.py "$OUT" | tee "$OUT/conv.md"
