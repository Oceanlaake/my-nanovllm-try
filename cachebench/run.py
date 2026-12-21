"""Prefix-cache benchmark runner (W5 measurement harness).

Examples (run from repo root, nano-vllm env active):
    python cachebench/run.py --workload shared --zipf 1.0
    python cachebench/run.py --workload shared --num-blocks 48          # KV-constrained
    python cachebench/run.py --workload multiturn
    python cachebench/run.py --workload shared --rate 8                 # online, Poisson arrivals
    python cachebench/run.py --workload shared --scheduler mypkg.sched:CacheAwareScheduler
    python cachebench/run.py --workload multiturn --rate 2 --think 2        # online: Poisson starts + think time
    python cachebench/run.py --workload multiturn --rate 2 --num-blocks 48 --max-active-convs 6 --conv-timeout 4
    python cachebench/run.py --workload multiturn --num-blocks 48 --trace auto   # -> cachebench/traces/<tag>.trace
    python cachebench/run.py --workload shared --cpu --trace t.trace     # no GPU: real scheduler, random tokens

Results go to cachebench/results/<tag>.json; see cachebench/README.md for metric definitions.
"""
import argparse
import dataclasses
import importlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)  # works with `python -I` too

if "--cpu" in sys.argv:  # must happen before anything imports nanovllm
    from cachebench.cpu_engine import install_stubs
    install_stubs()
from cachebench import workloads as W  # noqa: E402
from cachebench.core import Instrument, drive, drive_sessions, warm_up  # noqa: E402


def load_class(spec: str):
    mod, _, cls = spec.partition(":")
    return getattr(importlib.import_module(mod), cls)


def parse_range(s: str) -> tuple[int, int]:
    a, _, b = s.partition(",")
    return int(a), int(b or a)


def git_rev():
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def gpu_state():
    """Clock, temperature etc. right now, to spot a cold or throttled GPU afterwards."""
    keys = ["pstate", "clocks.sm", "temperature.gpu", "power.draw"]
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=" + ",".join(keys), "--format=csv,noheader,nounits"],
                                      text=True, timeout=10)
        return dict(zip(keys, (x.strip() for x in out.splitlines()[0].split(","))))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", choices=["random", "shared", "multiturn"], required=True)
    ap.add_argument("--tag", default="", help="result file name; auto-generated if empty")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(REPO, "cachebench", "results"))
    # engine
    ap.add_argument("--model", default=os.path.expanduser("~/huggingface/Qwen3-0.6B"))
    ap.add_argument("--mode", choices=["eager", "graph"], default="graph")
    ap.add_argument("--gpu-mem-util", type=float, default=0.8)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=512)
    ap.add_argument("--max-num-batched-tokens", type=int, default=16384)
    ap.add_argument("--num-blocks", type=int, default=0,
                    help="cap usable KV blocks (0 = all). Makes results GPU-independent and lets you squeeze the cache")
    ap.add_argument("--warmup-s", type=float, default=0.0,
                    help="GPU only: run unmeasured batches for at least this long, until their time is stable (max 4x). 0 = off")
    ap.add_argument("--scheduler", default="nanovllm.engine.scheduler:Scheduler",
                    help="module:Class, constructed as Class(config)")
    ap.add_argument("--temperature", type=float, default=0.6)
    # workload knobs
    ap.add_argument("--num-requests", type=int, default=128)
    ap.add_argument("--out-len", type=parse_range, default=(64, 256))
    ap.add_argument("--prompt-len", type=parse_range, default=(300, 1300), help="random workload")
    ap.add_argument("--num-prefixes", type=int, default=8, help="shared workload")
    ap.add_argument("--prefix-len", type=int, default=1024, help="shared workload")
    ap.add_argument("--suffix-len", type=parse_range, default=(32, 256), help="shared workload")
    ap.add_argument("--zipf", type=float, default=0.0, help="shared workload prefix popularity skew")
    ap.add_argument("--rate", type=float, default=0.0,
                    help="Poisson arrivals, 0 = offline. random/shared: requests/s; multiturn: conversation starts/s")
    ap.add_argument("--think", type=float, default=2.0, help="multiturn online: mean think time (s) between turns, 0 = back-to-back")
    ap.add_argument("--conversations", type=int, default=16, help="multiturn")
    ap.add_argument("--turns", type=int, default=6, help="multiturn")
    ap.add_argument("--first-len", type=int, default=512, help="multiturn")
    ap.add_argument("--user-len", type=parse_range, default=(64, 128), help="multiturn")
    ap.add_argument("--turn-out-len", type=int, default=128, help="multiturn")
    # conversation-aware admission control (multiturn online only)
    ap.add_argument("--max-active-convs", type=int, default=0,
                    help="N: at most this many conversations hold a slot; 0 = off, original scheduler")
    ap.add_argument("--conv-timeout", type=float, default=math.inf,
                    help="T: release the slot after this many seconds without a new turn (default: never)")
    ap.add_argument("--no-end-hint", action="store_true",
                    help="do not tell the scheduler which turn is a conversation's last, so only T releases slots")
    # trace / CPU mode
    ap.add_argument("--trace", default="",
                    help="write a block-level event trace here (for cachebench/sim); 'auto' = cachebench/traces/<tag>.trace")
    ap.add_argument("--cpu", action="store_true",
                    help="no model: real scheduler + random tokens. Block counters match GPU runs offline; online timings come from a cost model")
    ap.add_argument("--cpu-cost-scale", type=float, default=1.0, help="--cpu only: multiply the modelled step times")
    ap.add_argument("--cpu-total-blocks", type=int, default=133,
                    help="--cpu only: pretend the GPU has this many KV blocks (133 = RTX 4060 Laptop, graph mode)")
    args = ap.parse_args()
    if args.max_active_convs > 0:
        if args.workload != "multiturn" or args.rate <= 0:
            ap.error("--max-active-convs needs --workload multiturn with --rate > 0")
        if args.no_end_hint and math.isinf(args.conv_timeout):
            ap.error("--no-end-hint needs a finite --conv-timeout, otherwise slots are never released")
        if args.scheduler == ap.get_default("scheduler"):
            args.scheduler = "nanovllm.engine.conv_scheduler:ConvAdmissionScheduler"

    random.seed(args.seed)
    rng = random.Random(args.seed)

    warmup = None
    if args.cpu:
        from cachebench.cpu_engine import FakeEngine, StepCost
        llm = FakeEngine(args.seed, cost=StepCost(scale=args.cpu_cost_scale))
        cfg = SimpleNamespace(max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens,
                              max_model_len=args.max_model_len, eos=-1, kvcache_block_size=256,
                              num_kvcache_blocks=args.cpu_total_blocks)
        total_blocks = cfg.num_kvcache_blocks
        nb = total_blocks if args.num_blocks <= 0 else min(args.num_blocks, total_blocks)
        sched_cfg = SimpleNamespace(**vars(cfg))
    else:
        import torch
        from nanovllm import LLM, SamplingParams
        torch.manual_seed(args.seed)

        llm = LLM(args.model, enforce_eager=(args.mode == "eager"), tensor_parallel_size=1,
                  max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem_util,
                  max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens)
        llm.generate(["Benchmark: "], SamplingParams(max_tokens=16), use_tqdm=False)  # warm up
        if args.warmup_s > 0:
            wrng = random.Random(12345)  # own rng: the workload stays the same with and without warm-up
            sp = SamplingParams(max_tokens=64, ignore_eos=True)
            warmup = warm_up(lambda: llm.generate([W.rand_tokens(wrng, 512) for _ in range(8)], sp, use_tqdm=False),
                             args.warmup_s, 4 * args.warmup_s)
            print(f"[cachebench] warm-up {warmup}")

        # Fresh scheduler (and therefore an empty prefix cache) after warm-up, optionally with fewer blocks.
        cfg = llm.model_runner.config
        total_blocks = cfg.num_kvcache_blocks
        nb = total_blocks if args.num_blocks <= 0 else min(args.num_blocks, total_blocks)
        sched_cfg = SimpleNamespace(**{f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)})
    sched_cfg.num_kvcache_blocks = nb
    sched_cfg.max_active_convs, sched_cfg.conv_timeout = args.max_active_convs, args.conv_timeout
    llm.scheduler = load_class(args.scheduler)(sched_cfg)
    online_cpu = args.cpu and args.workload == "multiturn" and args.rate > 0
    clock = llm.clock if online_cpu else time.perf_counter
    sleep = llm.clock.sleep if online_cpu else time.sleep
    llm.scheduler.clock = clock
    bs = cfg.kvcache_block_size
    tag = args.tag or "_".join(x for x in [
        args.workload,
        f"z{args.zipf:g}" if args.workload == "shared" else "",
        f"r{args.rate:g}" if args.rate > 0 else "",
        f"t{args.think:g}" if args.workload == "multiturn" and args.rate > 0 else "",
        f"c{args.conversations}" if args.conversations != ap.get_default("conversations") else "",
        f"nb{nb}",
        f"N{args.max_active_convs}T{args.conv_timeout:g}" if args.max_active_convs > 0 else "",
        "nohint" if args.no_end_hint and args.max_active_convs > 0 else "",
        f"s{args.seed}" if args.seed else "",
        args.scheduler.rsplit(":", 1)[-1],
        "cpu" if args.cpu else "",
    ] if x)
    inst = Instrument(llm.scheduler, bs, clock)
    tracer = None
    if args.trace:
        from cachebench.trace import Tracer
        trace_path = os.path.join(REPO, "cachebench", "traces", f"{tag}.trace") if args.trace == "auto" else args.trace
        os.makedirs(os.path.dirname(os.path.abspath(trace_path)), exist_ok=True)
        tracer = Tracer(llm.scheduler, bs, trace_path)

    # Build workload and make sure every request can fit on its own.
    if args.workload == "multiturn":
        mt = W.MultiTurn(rng, args.conversations, args.turns, args.first_len, args.user_len, args.turn_out_len)
        longest = mt.max_total_len()
    else:
        if args.workload == "random":
            reqs = W.random_requests(rng, args.num_requests, args.prompt_len, args.out_len)
        else:
            reqs = W.shared_prefix_requests(rng, args.num_requests, args.num_prefixes, args.prefix_len,
                                            args.suffix_len, args.out_len, args.zipf)
        if args.rate > 0:
            W.assign_poisson_arrivals(rng, reqs, args.rate)
        longest = max(len(r.prompt) + r.max_tokens for r in reqs)
    need = -(-longest // bs)
    if longest > cfg.max_model_len or need > nb:
        sys.exit(f"longest request {longest} tokens needs {need} blocks; have {nb} blocks, max_model_len {cfg.max_model_len}")

    gpu_before = None if args.cpu else gpu_state()
    print(f"[cachebench] workload={args.workload} blocks={nb}/{total_blocks} block_size={bs} scheduler={args.scheduler}")
    if args.workload == "multiturn" and args.rate > 0:
        wall = drive_sessions(llm, mt, args.rate, args.think, rng, args.temperature,
                              end_hint=not args.no_end_hint, clock=clock, sleep=sleep)
    elif args.workload == "multiturn":
        wall = 0.0
        for t in range(args.turns):
            outs, w = drive(llm, mt.round_requests(t), args.temperature)
            wall += w
            mt.feed_outputs(outs)
            print(f"  turn {t + 1}/{args.turns}: {w:.2f}s")
    else:
        _, wall = drive(llm, reqs, args.temperature)

    gpu_after = None if args.cpu else gpu_state()
    if tracer:
        tracer.close()
    summ = inst.summary(wall)
    result = {
        "tag": tag,
        "args": {k: list(v) if isinstance(v, tuple) else "inf" if v == math.inf else v for k, v in vars(args).items()},
        "env": {"git": git_rev(),
                "gpu": "cpu-fake" if args.cpu else torch.cuda.get_device_name(0),
                "torch": None if args.cpu else torch.__version__,
                "python": platform.python_version()},
        "kv": {"total_blocks": total_blocks, "used_blocks": nb, "block_size": bs},
        "warmup": warmup,
        "gpu_state": {"before": gpu_before, "after": gpu_after},
        **summ,
    }
    if args.max_active_convs > 0:
        result["conv_timeouts"] = llm.scheduler.conv_timeouts
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{tag}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)

    c = summ["counters"]
    print(f"[cachebench] {tag}")
    print(f"  throughput   out {summ['output_throughput_tok_s']} tok/s | total {summ['total_throughput_tok_s']} tok/s | wall {summ['wall_s']}s")
    print(f"  prefix hit   {summ['block_hit_rate']:.1%} (ideal {summ['ideal_block_hit_rate']:.1%}) | prefill compute ratio {summ['prefill_compute_ratio']}")
    print(f"  preemptions  {c['preemptions']} (re-prefills {c['realloc_calls']}) | same-step duplicate blocks {c['same_step_dup_blocks']}")
    print(f"  TTFT         p50 {summ['ttft_s']['p50']}s p99 {summ['ttft_s']['p99']}s | E2E p99 {summ['e2e_s']['p99']}s")
    if "conversations" in summ:
        q = summ["conversations"]
        print(f"  conv queue   steps mean {q['queue_steps_total']['mean']} max {q['queue_steps_total']['max']} | "
              f"seconds mean {q['queue_s_total']['mean']} max {q['queue_s_total']['max']}")
    print(f"  -> {path}")


if __name__ == "__main__":
    main()
