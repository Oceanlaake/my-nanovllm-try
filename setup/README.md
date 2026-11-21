# nano-vllm WSL2 环境：使用与复现

本目录是 `/home/dev/workspace/nano-vllm` 的环境配置、验证与 benchmark 资料，
已纳入项目仓库（`setup/`），随代码一起提交。

## 快速使用

```bash
conda activate nano-vllm
cd /home/dev/workspace/nano-vllm

# 官方示例（Qwen3-0.6B）
HF_HOME=/home/dev/huggingface/.cache HF_HUB_OFFLINE=1 python example.py

# 更快：关闭 enforce_eager，使用 CUDA graph
python - <<'PY'
from nanovllm import LLM, SamplingParams
llm = LLM("/home/dev/huggingface/Qwen3-0.6B",
          enforce_eager=False, tensor_parallel_size=1,
          gpu_memory_utilization=0.8)
out = llm.generate(["Hello, Nano-vLLM."],
                   SamplingParams(temperature=0.6, max_tokens=128))
print(out[0]["text"])
PY
```

> 在 WSL2 下 Windows 桌面会占用一部分显存；若出现显存不足，把
> `gpu_memory_utilization` 降到 0.8 或更低。

## 重跑验证

```bash
bash setup/run_validation.sh
```

依次执行：

1. FlashAttention 三条调用路径的数值测试
2. Triton kernel 测试
3. nano-vllm eager benchmark
4. nano-vllm CUDA graph benchmark（`gpu_memory_utilization=0.8`）
5. 汇总表格

结果写入 `results/`，日志写入 `logs/`。

## 单独运行 benchmark

```bash
python -I setup/bench/phase7_bench.py --mode eager
python -I setup/bench/phase7_bench.py --mode graph --gpu-mem-util 0.8
python -I setup/bench/summarize_results.py
```

## 关键版本

- Python 3.11.18 / torch 2.5.1+cu124 / triton 3.1.0
- transformers 4.57.6（固定，避免 5.x 要求 torch>=2.6）
- flash-attn 2.8.3.post2（cp311 + torch2.5 + cu12 + cxx11abiFALSE wheel）
- 未安装 CUDA Toolkit；Triton 自带 ptxas，torch 自带 CUDA runtime

详见 `INSTALL_RECORD.md` 与 `VERSIONS.txt`。

## 目录

```
README.md                 本文件
INSTALL_RECORD.md         完整安装/验证记录与性能结果
VERSIONS.txt              pip freeze、GPU/驱动、模型 sha256
MODEL.txt                 模型 revision 与元数据
run_validation.sh         一键验证脚本
tests/                    FlashAttention / Triton 测试
bench/                    benchmark 与汇总脚本
results/                  benchmark JSON
logs/                     各阶段日志（含 2026-11-21 官方 bench.py 基线）
```

> flash-attn wheel（244 MiB）超过 GitHub 单文件限制，未纳入仓库；需要时从
> `INSTALL_RECORD.md` 2.2 的 Release URL 重新下载。
