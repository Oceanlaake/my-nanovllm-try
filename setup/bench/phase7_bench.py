"""Reproducible nano-vllm benchmark for Qwen3-0.6B on RTX 4060 Laptop (8GB).

Usage:
    python -I phase7_bench.py --mode eager
    python -I phase7_bench.py --mode graph

Measures:
  * model load time and KV-cache capacity
  * single-request TTFT / TPOT / total latency (driven through llm.step())
  * long generation crossing 256-token KV blocks
  * prefix-cache hit size (block manager introspection)
  * multi-request throughput (32 sequences)
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time

import torch
from transformers import AutoTokenizer

from nanovllm import LLM, SamplingParams
from nanovllm.engine.sequence import Sequence

MODEL_DIR = os.path.expanduser("~/huggingface/Qwen3-0.6B")
RESULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
GIB = 2**30


def gpu_mem():
    free, total = torch.cuda.mem_get_info()
    return {
        "total_gib": round(total / GIB, 3),
        "free_gib": round(free / GIB, 3),
        "used_by_all_gib": round((total - free) / GIB, 3),
        "torch_allocated_gib": round(torch.cuda.memory_allocated() / GIB, 3),
        "torch_reserved_gib": round(torch.cuda.memory_reserved() / GIB, 3),
        "torch_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / GIB, 3),
    }


def make_text_prompt(tokenizer, target_len, offset):
    """Deterministic text prompt of approximately target_len tokens."""
    base = (
        "The quick brown fox jumps over the lazy dog. "
        "Artificial intelligence systems process natural language efficiently. "
        "Kernel fusion reduces memory traffic during transformer inference. "
    )
    ids = tokenizer.encode((base * 200)[: max(1, target_len * 8)])
    # rotate to add controlled variety while keeping real text tokens
    ids = (ids * 2)[offset: offset + target_len]
    return ids


def step_generate(llm, prompt_ids, sampling_params):
    """Drive LLMEngine.step() directly and record per-step durations."""
    llm.add_request(prompt_ids, sampling_params)
    step_times = []
    ttft = None
    final_outputs = None
    t_start = time.perf_counter()
    while not llm.is_finished():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outputs, num_tokens = llm.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        step_times.append(dt)
        if ttft is None and num_tokens > 0:
            ttft = time.perf_counter() - t_start
        final_outputs = outputs
    wall = time.perf_counter() - t_start
    token_ids = final_outputs[0][1] if final_outputs else []
    return {
        "prompt_tokens": len(prompt_ids),
        "output_tokens": len(token_ids),
        "ttft_s": round(ttft, 6) if ttft is not None else None,
        "mean_decode_step_s": round(statistics.mean(step_times[1:]), 6) if len(step_times) > 1 else None,
        "decode_steps": max(0, len(step_times) - 1),
        "wall_s": round(wall, 6),
        "step_times_s": [round(x, 6) for x in step_times],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eager", "graph"], default="eager")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem-util", type=float, default=0.9)
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    os.makedirs(RESULT_DIR, exist_ok=True)

    print("=" * 70)
    print(f"nano-vllm phase7 benchmark | mode={args.mode} | gpu_util={args.gpu_mem_util}")
    print("torch:", torch.__version__, "| triton:", __import__("triton").__version__,
          "| flash_attn:", __import__("flash_attn").__version__)
    print("GPU:", torch.cuda.get_device_name(0), "| capability:", torch.cuda.get_device_capability(0))
    print("mem before load:", gpu_mem())
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    llm = LLM(
        MODEL_DIR,
        enforce_eager=(args.mode == "eager"),
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
    )
    load_s = time.perf_counter() - t0
    torch.cuda.synchronize()

    cfg = llm.model_runner.config
    kv = llm.model_runner.kv_cache
    kv_info = {
        "num_kvcache_blocks": cfg.num_kvcache_blocks,
        "block_size": cfg.kvcache_block_size,
        "kv_cache_shape": list(kv.shape),
        "kv_cache_dtype": str(kv.dtype),
        "kv_cache_gib": round(kv.numel() * kv.element_size() / GIB, 3),
        "kv_capacity_tokens": cfg.num_kvcache_blocks * cfg.kvcache_block_size,
    }
    print(f"model load time: {load_s:.2f}s")
    print("kv cache:", kv_info)
    print("mem after load:", gpu_mem())

    results = {
        "mode": args.mode,
        "model": MODEL_DIR,
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "flash_attn": __import__("flash_attn").__version__,
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "load_s": round(load_s, 3),
        "kv_cache": kv_info,
        "mem_after_load": gpu_mem(),
    }

    # ---- warmup (not measured) ----
    warm_prompt = tokenizer.encode("Hello, Nano-vLLM.")
    llm.generate([warm_prompt], SamplingParams(temperature=0.6, max_tokens=8), use_tqdm=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(f"warmup done | mem: {gpu_mem()}")

    # ---- 1) single request latency (short prompt) ----
    prompt = make_text_prompt(tokenizer, 128, 0)
    sp = SamplingParams(temperature=0.6, max_tokens=128, ignore_eos=True)
    single = step_generate(llm, prompt, sp)
    print("\n[1] single request 128 in / 128 out")
    print(json.dumps(single, indent=2))
    results["single_short"] = single
    results["mem_after_single"] = gpu_mem()

    # ---- 1b) end-to-end single request (no per-step synchronize) ----
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    e2e_outputs = llm.generate(
        [make_text_prompt(tokenizer, 128, 0)],
        SamplingParams(temperature=0.6, max_tokens=128, ignore_eos=True),
        use_tqdm=False,
    )
    torch.cuda.synchronize()
    e2e_wall = time.perf_counter() - t0
    e2e = {
        "prompt_tokens": 128,
        "output_tokens": len(e2e_outputs[0]["token_ids"]),
        "wall_s": round(e2e_wall, 6),
        "end_to_end_tok_s": round(len(e2e_outputs[0]["token_ids"]) / e2e_wall, 2),
        "decode_tok_s_excluding_prefill": round(
            (len(e2e_outputs[0]["token_ids"]) - 1) / (e2e_wall - single["ttft_s"]), 2
        ),
    }
    print("\n[1b] end-to-end single request (no per-step sync)")
    print(json.dumps(e2e, indent=2))
    results["single_short_e2e"] = e2e

    # ---- 2) long generation crossing KV block boundary ----
    prompt_long = make_text_prompt(tokenizer, 600, 7)
    sp_long = SamplingParams(temperature=0.6, max_tokens=300, ignore_eos=True)
    long_run = step_generate(llm, prompt_long, sp_long)
    print("\n[2] long request 600 in / 300 out (crosses 256-token blocks)")
    print(json.dumps(long_run, indent=2))
    results["long_request"] = long_run
    results["mem_after_long"] = gpu_mem()

    # ---- 3) prefix-cache hit measurement ----
    # The 600-token prompt just ran; full non-tail blocks (2 x 256) remain hashed.
    probe = Sequence(prompt_long, SamplingParams(temperature=0.6, max_tokens=1))
    cached_blocks = llm.scheduler.block_manager.can_allocate(probe)
    cached_tokens = max(0, cached_blocks) * cfg.kvcache_block_size
    print("\n[3] prefix cache probe on identical 600-token prompt")
    print(f"cached_blocks={cached_blocks} cached_tokens={cached_tokens}")
    sp_cached = SamplingParams(temperature=0.6, max_tokens=1, ignore_eos=True)
    cached_run = step_generate(llm, prompt_long, sp_cached)
    print(json.dumps(cached_run, indent=2))
    results["prefix_cache"] = {
        "cached_blocks": cached_blocks,
        "cached_tokens": cached_tokens,
        "reuse_request": cached_run,
    }

    # ---- 4) multi-request throughput ----
    rng = random.Random(0)
    num_seqs = 32
    prompts, sps, out_lens = [], [], []
    for i in range(num_seqs):
        plen = rng.randint(100, 512)
        olen = rng.randint(64, 192)
        prompts.append(make_text_prompt(tokenizer, plen, rng.randint(0, 50)))
        sps.append(SamplingParams(temperature=0.6, max_tokens=olen, ignore_eos=True))
        out_lens.append(olen)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sps, use_tqdm=False)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    got = sum(len(o["token_ids"]) for o in outputs)
    throughput = got / wall
    multi = {
        "num_requests": num_seqs,
        "total_output_tokens": got,
        "expected_output_tokens": sum(out_lens),
        "wall_s": round(wall, 4),
        "throughput_tok_s": round(throughput, 2),
        "mem_peak_during": gpu_mem(),
    }
    print("\n[4] multi-request throughput")
    print(json.dumps(multi, indent=2))
    results["multi_request"] = multi
    results["mem_final"] = gpu_mem()

    nvidia_smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout.strip()
    results["nvidia_smi_after"] = nvidia_smi

    out_path = os.path.join(RESULT_DIR, f"phase7-{args.mode}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
