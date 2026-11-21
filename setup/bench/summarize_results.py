"""Print a markdown comparison of phase7 eager/graph benchmark results."""
import json
import os
import sys

RESULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def load(mode):
    path = os.path.join(RESULT_DIR, f"phase7-{mode}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fmt(v, nd=2, suffix=""):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}{suffix}"
    return f"{v}{suffix}"


def main():
    rows = []
    for mode in ("eager", "graph"):
        r = load(mode)
        if r is None:
            continue
        s, e, l, m = r["single_short"], r["single_short_e2e"], r["long_request"], r["multi_request"]
        rows.append([
            mode,
            fmt(r["load_s"], 2, " s"),
            f"{r['kv_cache']['num_kvcache_blocks']} / {r['kv_cache']['kv_cache_gib']:.2f} GiB",
            fmt(s["ttft_s"] * 1000, 1, " ms"),
            fmt(s["mean_decode_step_s"] * 1000, 2, " ms"),
            fmt(e["end_to_end_tok_s"], 1, " tok/s"),
            fmt(l["wall_s"], 2, " s"),
            fmt(m["throughput_tok_s"], 1, " tok/s"),
            fmt(r["mem_final"]["torch_peak_allocated_gib"], 2, " GiB"),
        ])

    headers = ["mode", "load", "KV blocks / size", "TTFT", "decode step", "single e2e",
               "600in/300out", "32-req throughput", "peak torch alloc"]
    widths = [max(len(str(row[i])) for row in rows + [headers]) for i in range(len(headers))]
    print("| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |")
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for row in rows:
        print("| " + " | ".join(str(c).ljust(w) for c, w in zip(row, widths)) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
