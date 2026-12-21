"""CPU sweep of conversation-aware admission control: real scheduler, virtual clock, many seeds.

    python cachebench/sweep_conv.py cachebench/results/conv_sweep.csv            # full sweep
    python cachebench/sweep_conv.py out.csv --rates 1 --thinks 2 --N 0,5 --T inf --seeds 5

One csv row per configuration: means over seeds, plus the standard error of the hit rate and of
the paired difference to N=0 (same seed, same rate / think / conversations).
"""
import argparse
import csv
import itertools
import json
import os
import statistics as st
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def metrics(r):
    q, c = r["conversations"], r["counters"]
    return dict(hit=r["block_hit_rate"], ideal=r["ideal_block_hit_rate"], preempt=c["preemptions"],
                prefill_ratio=r["prefill_compute_ratio"], out_tok_s=r["output_throughput_tok_s"], wall=r["wall_s"],
                q_steps=q["queue_steps_total"]["mean"], q_steps_first=q["queue_steps_first"]["mean"],
                q_steps_max=q["queue_steps_total"]["max"], q_s=q["queue_s_total"]["mean"], q_s_max=q["queue_s_total"]["max"],
                ttft_mean=r["ttft_s"]["mean"], ttft_p50=r["ttft_s"]["p50"], ttft_p99=r["ttft_s"]["p99"],
                later_ttft_mean=q["later_turn_ttft_s"]["mean"], later_ttft_p99=q["later_turn_ttft_s"]["p99"],
                tpot=r["tpot_s"]["mean"], conv_s=q["duration_s"]["mean"], timeouts=r.get("conv_timeouts", 0))


def run(job):
    (rate, think, convs, N, T, hint, scale), seed, nb, d = job
    tag = f"{rate}_{think}_{convs}_{N}_{T}_{hint}_{scale}_{seed}"
    cmd = [sys.executable, "-I", os.path.join(HERE, "run.py"), "--cpu", "--workload", "multiturn", "--num-blocks", str(nb),
           "--rate", rate, "--think", think, "--conversations", convs, "--seed", str(seed), "--tag", tag, "--out-dir", d,
           "--max-active-convs", N, "--conv-timeout", T, "--cpu-cost-scale", scale]
    if hint == "0" and N != "0":
        cmd.append("--no-end-hint")
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"{' '.join(cmd)}\n{p.stderr}")
    with open(os.path.join(d, tag + ".json")) as f:
        return metrics(json.load(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ls = lambda s: s.split(",")
    ap.add_argument("--rates", type=ls, default=ls("0.5,1,2,4"))
    ap.add_argument("--thinks", type=ls, default=ls("0,2,8"))
    ap.add_argument("--convs", type=ls, default=ls("16"))
    ap.add_argument("--N", type=ls, default=ls("0,4,5,6,8,10"))
    ap.add_argument("--T", type=ls, default=ls("0,1,2,4,8,inf"))
    ap.add_argument("--hints", type=ls, default=ls("1"), help="1 = scheduler is told the last turn, 0 = timeout only")
    ap.add_argument("--scales", type=ls, default=ls("1"), help="step time multipliers")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--num-blocks", type=int, default=48)
    a = ap.parse_args()

    cfgs = []
    for rate, think, convs, N, T, hint, scale in itertools.product(a.rates, a.thinks, a.convs, a.N, a.T, a.hints, a.scales):
        if N == "0":
            T, hint = "inf", "1"        # baseline has no T
        elif think == "0" and T != "inf" and hint == "1":
            T = "0"                     # back-to-back turns return at once: every finite T is the same
        if N != "0" and hint == "0" and T == "inf":
            continue
        cfg = (rate, think, convs, N, T, hint, scale)
        if cfg not in cfgs:
            cfgs.append(cfg)
    res = {}
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(os.cpu_count()) as ex:
        jobs = [(c, s, a.num_blocks, d) for c in cfgs for s in range(a.seeds)]
        for (c, s, *_), m in zip(jobs, ex.map(run, jobs)):
            res.setdefault(c, []).append(m)

    sem = lambda xs: st.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else 0.0
    with open(a.out, "w", newline="") as f:
        w = None
        for c, ms in res.items():
            row = dict(zip(["rate", "think", "convs", "N", "T", "hint", "cost_scale"], c), seeds=len(ms))
            row.update({k: round(st.mean(m[k] for m in ms), 4) for k in ms[0]})
            row["hit_sem"] = round(sem([m["hit"] for m in ms]), 4)
            base = res.get(c[:3] + ("0", "inf", "1") + c[6:])
            if base:
                diff = [m["hit"] - b["hit"] for m, b in zip(ms, base)]
                row["hit_gain"], row["hit_gain_sem"] = round(st.mean(diff), 4), round(sem(diff), 4)
            if w is None:
                w = csv.DictWriter(f, list(row))
                w.writeheader()
            w.writerow(row)
    print(f"{len(cfgs)} configs x {a.seeds} seeds -> {a.out}")


if __name__ == "__main__":
    main()
