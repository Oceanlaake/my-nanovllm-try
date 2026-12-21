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
rows, warm = [], []
for p in sorted(glob.glob(os.path.join(d, pattern))):
    with open(p) as f:
        r = json.load(f)
    c = r["counters"]
    if r.get("warmup"):
        w, g = r["warmup"], r["gpu_state"]
        show = lambda x: "/".join(x.values()) if x else "?"
        warm.append([r["tag"], w["stable"], w["total_s"], w["first_round_s"], w["last_round_s"], show(g["before"]), show(g["after"])])
    rows.append([
        r["tag"], r["kv"]["used_blocks"],
        f"{r['block_hit_rate']:.1%}", f"{r['ideal_block_hit_rate']:.1%}",
        r["prefill_compute_ratio"], c["same_step_dup_blocks"], c["preemptions"],
        r["output_throughput_tok_s"], r["ttft_s"]["p50"], r["ttft_s"]["p99"], r["e2e_s"]["p99"],
    ])
    if "conversations" in r:  # multiturn online runs since conversation-aware admission
        q = r["conversations"]
        rows[-1] += [r["ttft_s"]["mean"], q["later_turn_ttft_s"]["mean"], q["queue_steps_total"]["mean"], q["duration_s"]["mean"]]
head = ["tag", "blocks", "hit", "ideal hit", "prefill ratio", "dup blocks", "preempt", "out tok/s", "TTFT p50", "TTFT p99", "E2E p99"]
if any(len(row) > len(head) for row in rows):
    head += ["TTFT mean", "later-turn TTFT", "queue steps/conv", "conv duration"]
    rows = [row + [""] * (len(head) - len(row)) for row in rows]
print("| " + " | ".join(head) + " |")
print("|" + "---|" * len(head))
for row in rows:
    print("| " + " | ".join(str(x) for x in row) + " |")
if warm:
    print("\n| tag | warm-up stable | warm-up s | first round s | last round s | GPU before (pstate/MHz/C/W) | GPU after |")
    print("|" + "---|" * 7)
    for row in warm:
        print("| " + " | ".join(str(x) for x in row) + " |")
