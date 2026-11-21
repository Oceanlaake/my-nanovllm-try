"""Standalone FlashAttention GPU validation for the nano-vllm environment.

Covers the exact three call paths used by nanovllm/layers/attention.py:
  1. flash_attn_varlen_func, dense K/V          (normal prefill)
  2. flash_attn_varlen_func, paged K/V cache    (prefix-cache prefill)
  3. flash_attn_with_kvcache, paged K/V cache   (decode)

Run:  python -I test_flash_attn.py
"""
import math
import sys

import torch
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
DEVICE = "cuda"
DTYPE = torch.float16
H_Q, H_KV, HEAD_DIM = 16, 8, 64
PAGE = 256


def ref_attention(q, k, v, causal=True, scale=None):
    """q: [Lq, Hq, D], k/v: [Lk, Hk, D]. Returns [Lq, Hq, D] fp16."""
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    rep = q.shape[1] // k.shape[1]
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    qf = q.transpose(0, 1).float()
    kf = k.transpose(0, 1).float()
    vf = v.transpose(0, 1).float()
    q_len, k_len = qf.shape[1], kf.shape[1]
    scores = qf @ kf.transpose(-1, -2) * scale
    if causal:
        q_pos = torch.arange(q_len, device=q.device).unsqueeze(1) + (k_len - q_len)
        k_pos = torch.arange(k_len, device=q.device).unsqueeze(0)
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
    probs = scores.softmax(-1)
    return (probs @ vf).transpose(0, 1).to(DTYPE)


def gather_paged(cache, block_row, seq_len):
    """cache: [num_blocks, PAGE, Hk, D] -> dense [seq_len, Hk, D]."""
    n = (seq_len + PAGE - 1) // PAGE
    blocks = block_row[:n].long()
    return cache[blocks].reshape(-1, cache.shape[2], cache.shape[3])[:seq_len]


def check(name, out, ref, atol=2e-2, rtol=2e-2):
    diff = (out.float() - ref.float()).abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    ok = torch.allclose(out.float(), ref.float(), atol=atol, rtol=rtol)
    print(f"  {name:32s} max_abs={max_abs:.5f} mean_abs={mean_abs:.6f} "
          f"{'PASS' if ok else 'FAIL'}")
    return ok, max_abs


def test_varlen_dense():
    lens = [128, 96, 33]
    q = (torch.randn(sum(lens), H_Q, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.5)
    k = (torch.randn(sum(lens), H_KV, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.5)
    v = (torch.randn(sum(lens), H_KV, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.5)
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(lens), 0).tolist()),
                      dtype=torch.int32, device=DEVICE)
    out = flash_attn_varlen_func(q, k, v, cu, cu, max(lens), max(lens), causal=True)
    ref = torch.cat([
        ref_attention(q[cu[i]:cu[i + 1]], k[cu[i]:cu[i + 1]], v[cu[i]:cu[i + 1]])
        for i in range(len(lens))
    ])
    return check("varlen dense", out, ref)


def test_varlen_paged():
    # Two prefix-cache prefill chunks: q 16/8 tokens, total KV 32/20 tokens.
    q_lens, k_lens = [16, 8], [32, 20]
    q = (torch.randn(sum(q_lens), H_Q, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.5)
    num_blocks = 4
    k_cache = (torch.randn(num_blocks, PAGE, H_KV, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.5)
    v_cache = (torch.randn(num_blocks, PAGE, H_KV, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.5)
    block_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=DEVICE)
    cu_q = torch.tensor([0] + list(torch.cumsum(torch.tensor(q_lens), 0).tolist()),
                        dtype=torch.int32, device=DEVICE)
    cu_k = torch.tensor([0] + list(torch.cumsum(torch.tensor(k_lens), 0).tolist()),
                        dtype=torch.int32, device=DEVICE)
    out = flash_attn_varlen_func(q, k_cache, v_cache, cu_q, cu_k,
                                 max(q_lens), max(k_lens), causal=True,
                                 block_table=block_table)
    refs = []
    for i in range(len(q_lens)):
        kd = gather_paged(k_cache, block_table[i], k_lens[i])
        vd = gather_paged(v_cache, block_table[i], k_lens[i])
        refs.append(ref_attention(q[cu_q[i]:cu_q[i + 1]], kd, vd))
    return check("varlen paged (prefix cache)", out, torch.cat(refs))


def test_kvcache_decode():
    batch, q_len = 3, 1
    cache_lens = [300, 257, 33]  # first two span 2 pages
    num_blocks = 6
    k_cache = (torch.randn(num_blocks, PAGE, H_KV, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.5)
    v_cache = (torch.randn(num_blocks, PAGE, H_KV, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.5)
    block_table = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32, device=DEVICE)
    q = (torch.randn(batch, q_len, H_Q, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.5)
    out = flash_attn_with_kvcache(
        q, k_cache, v_cache,
        cache_seqlens=torch.tensor(cache_lens, dtype=torch.int32, device=DEVICE),
        block_table=block_table, causal=True,
    )
    refs = []
    for i in range(batch):
        kd = gather_paged(k_cache, block_table[i], cache_lens[i])
        vd = gather_paged(v_cache, block_table[i], cache_lens[i])
        refs.append(ref_attention(q[i], kd, vd).unsqueeze(0))
    return check("decode paged (kvcache)", out, torch.cat(refs))


def main():
    import flash_attn
    print("===== FlashAttention environment =====")
    print("flash_attn version :", flash_attn.__version__)
    print("flash_attn file    :", flash_attn.__file__)
    print("torch              :", torch.__version__)
    print("GPU                :", torch.cuda.get_device_name(0))
    print("capability         :", torch.cuda.get_device_capability(0))
    print()
    print("===== numerical tests vs PyTorch reference =====")
    results = [test_varlen_dense(), test_varlen_paged(), test_kvcache_decode()]
    torch.cuda.synchronize()
    print()
    ok = all(r[0] for r in results)
    print("RESULT:", "ALL PASS" if ok else "FAILURE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
