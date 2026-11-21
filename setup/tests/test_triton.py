"""Standalone Triton GPU smoke test for the nano-vllm environment."""
import sys

import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * n_cols + cols, num / den, mask=mask)


def main():
    torch.manual_seed(0)
    print("triton:", triton.__version__)
    print("GPU   :", torch.cuda.get_device_name(0))

    n = 100_000
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    out = torch.empty_like(x)
    BLOCK = 1024
    add_kernel[(triton.cdiv(n, BLOCK),)](x, y, out, n, BLOCK=BLOCK)
    torch.cuda.synchronize()
    err = (out - (x + y)).abs().max().item()
    ok_add = torch.allclose(out, x + y)
    print(f"add kernel    : max_abs={err:.2e} {'PASS' if ok_add else 'FAIL'}")

    rows, cols = 128, 1000
    z = torch.randn(rows, cols, device="cuda")
    zout = torch.empty_like(z)
    softmax_kernel[(rows,)](z, zout, cols, BLOCK=1024)
    torch.cuda.synchronize()
    ref = torch.softmax(z, dim=-1)
    err2 = (zout - ref).abs().max().item()
    ok_sm = torch.allclose(zout, ref, atol=1e-5, rtol=1e-5)
    print(f"softmax kernel: max_abs={err2:.2e} {'PASS' if ok_sm else 'FAIL'}")

    print("RESULT:", "ALL PASS" if (ok_add and ok_sm) else "FAILURE")
    return 0 if (ok_add and ok_sm) else 1


if __name__ == "__main__":
    sys.exit(main())
