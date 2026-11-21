#!/usr/bin/env bash
# Re-run all validation and benchmark stages for the nano-vllm WSL2 environment.
# Requires the nano-vllm conda env to be active (or python on PATH to be that env).
set -euo pipefail

SETUP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SETUP_DIR")"
LOG_DIR="$SETUP_DIR/logs"
RESULT_DIR="$SETUP_DIR/results"
EXPECTED_PREFIX="/home/dev/miniforge3/envs/nano-vllm"

mkdir -p "$LOG_DIR" "$RESULT_DIR"

actual_prefix="$(python -c 'import sys; print(sys.prefix)')"
if [[ "$actual_prefix" != "$EXPECTED_PREFIX" ]]; then
    echo "ERROR: wrong Python environment: $actual_prefix" >&2
    echo "Run: conda activate nano-vllm" >&2
    exit 1
fi

cd "$REPO_DIR"
export HF_HOME="${HF_HOME:-/home/dev/huggingface/.cache}"
export HF_HUB_OFFLINE=1

echo "=== git commit ==="
git rev-parse HEAD
git status --porcelain

echo "=== 1/4 FlashAttention numerical tests ==="
python -I "$SETUP_DIR/tests/test_flash_attn.py" 2>&1 | tee "$LOG_DIR/revalidate-flash-attn.log"

echo "=== 2/4 Triton GPU tests ==="
python -I "$SETUP_DIR/tests/test_triton.py" 2>&1 | tee "$LOG_DIR/revalidate-triton.log"

echo "=== 3/4 nano-vllm benchmark: eager ==="
python -I "$SETUP_DIR/bench/phase7_bench.py" --mode eager 2>&1 | tee "$LOG_DIR/revalidate-bench-eager.log"

echo "=== 4/4 nano-vllm benchmark: CUDA graph (gpu util 0.8) ==="
python -I "$SETUP_DIR/bench/phase7_bench.py" --mode graph --gpu-mem-util 0.8 2>&1 | tee "$LOG_DIR/revalidate-bench-graph.log"

echo "=== summary ==="
python -I "$SETUP_DIR/bench/summarize_results.py" | tee "$LOG_DIR/revalidate-summary.md"

echo "Done. Logs: $LOG_DIR  Results: $RESULT_DIR"
