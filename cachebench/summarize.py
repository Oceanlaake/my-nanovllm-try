"""Print all results in cachebench/results/ as one markdown table.

    python cachebench/summarize.py [results_dir] [glob]     e.g. summarize.py "" "*_r*"  (online runs only)
"""
import glob
import json
import os
import sys

d = (sys.argv[1] if len(sys.argv) > 1 else "") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
pattern = sys.argv[2] if len(sys.argv) > 2 else "*.json"
if not pattern.endswith(".json"):
    pattern += ".json"
rows = []
for p in sorted(glob.glob(os.path.join(d, pattern))):
    with open(p) as f:
        r = json.load(f)
    c = r["counters"]
    rows.append([
        r["tag"], r["kv"]["used_blocks"],
        f"{r['block_hit_rate']:.1%}", f"{r['ideal_block_hit_rate']:.1%}",
        r["prefill_compute_ratio"], c["same_step_dup_blocks"], c["preemptions"],
        r["output_throughput_tok_s"], r["ttft_s"]["p50"], r["ttft_s"]["p99"], r["e2e_s"]["p99"],
    ])
head = ["tag", "blocks", "hit", "ideal hit", "prefill ratio", "dup blocks", "preempt", "out tok/s", "TTFT p50", "TTFT p99", "E2E p99"]
print("| " + " | ".join(head) + " |")
print("|" + "---|" * len(head))
for row in rows:
    print("| " + " | ".join(str(x) for x in row) + " |")
