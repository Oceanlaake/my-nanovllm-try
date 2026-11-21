# nano-vllm WSL2 GPU 环境安装与验证记录

> 2026-11-21：本记录由 `/home/dev/nano-vllm-setup/` 迁入仓库 `setup/`。

- 日期：2026-11-17
- 主机：Windows 11 + WSL2 Ubuntu 24.04.5 LTS
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB，sm_89
- 项目：`/home/dev/workspace/nano-vllm`
- Git commit：`bb823b3e06983d71485a8e1f23715ebd87d98ef8`（工作区 clean）
- 结论：**环境可用；Qwen3-0.6B 推理、KV cache、prefix cache、Triton、FlashAttention 均实测通过。**
- 日志目录：`/home/dev/workspace/nano-vllm/setup/logs/`
- 结果目录：`/home/dev/workspace/nano-vllm/setup/results/`

---

## 1. 最终环境版本清单

| 组件 | 版本 / 状态 |
|---|---|
| OS | Ubuntu 24.04.5 LTS，WSL2 内核 6.18.58.1-microsoft-standard-WSL2 |
| CPU / 内存 / 磁盘 | 32 vCPU / 15 GiB / 945 GiB 可用 |
| Conda env | `nano-vllm` → `/home/dev/miniforge3/envs/nano-vllm` |
| Python | 3.11.18 |
| PyTorch | 2.5.1+cu124（CUDA Runtime 12.4） |
| Triton | 3.1.0（自带 ptxas） |
| NumPy | 2.4.6 |
| transformers | **4.57.6（固定）** |
| tokenizers | 0.22.2 |
| huggingface_hub | 0.36.2 |
| safetensors | 0.8.0 |
| FlashAttention | **2.8.3.post2**，wheel 文件：`flash_attn-2.8.3.post2+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl` |
| einops | 0.8.2 |
| xxhash | 4.1.0 |
| ninja | 1.13.2（Python 包；系统另有 ninja 1.11.1） |
| packaging | 26.3（原环境已有，未改动） |
| setuptools / wheel | 84.2.1 / 0.48.0 |
| CUDA Toolkit / nvcc | **未安装**（有意为之，见 2.3） |
| Linux 驱动 | 未安装；WSL 提供 `/usr/lib/wsl/lib/libcuda.so.1` |
| Windows 驱动 | NVIDIA-SMI 615.78.02，KMD 617.14，CUDA UMD 13.4 |
| PyTorch CXX11 ABI | `False`（决定了 flash-attn wheel 的 `cxx11abiFALSE`） |
| 模型 | Qwen/Qwen3-0.6B，revision `c1899de289a04d12100db370d81485cdf75e47ca`，本地 `/home/dev/huggingface/Qwen3-0.6B` |
| 模型文件 | `model.safetensors` sha256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` |

完整 `pip freeze` 见 `VERSIONS.txt`；模型信息见 `MODEL.txt`。

FlashAttention wheel 的 SHA-256：

```
bfb344fdc077b954fdd029a865b0812de2eb4174500825ec3d6dd9889a0fba9f
```

与 GitHub Release 官方 digest 一致。244 MiB 的 wheel 未纳入仓库（超过 GitHub
单文件限制），需要时按 2.2 的 Release URL 重新下载。

---

## 2. 关键决策

### 2.1 为什么固定 transformers 4.57.6，而不是最新 5.23.0

- 项目要求 `transformers>=4.51.0`，直接安装会选 5.23.0。
- transformers 5.23.0 的依赖声明要求 `torch>=2.6`，而当前环境是已稳定工作的 torch 2.5.1+cu124。
- transformers 4.57.6 是最后的 4.x，要求 `torch>=2.2`，完整支持 Qwen3。
- 因此**不做 PyTorch 升级**，固定 transformers 为 4.57.6。

### 2.2 为什么使用预编译 FlashAttention wheel

精确匹配四项条件：

| 条件 | 当前环境 | wheel 要求 |
|---|---|---|
| Python | cp311 | cp311 |
| PyTorch | 2.5.1 | torch2.5 |
| CUDA | 12.x (cu124) | cu12 |
| C++ ABI | `_GLIBCXX_USE_CXX11_ABI=False` | cxx11abiFALSE |
| 平台 | linux x86_64 | linux_x86_64 |

wheel 来源：

```
https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/
flash_attn-2.8.3.post2%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
```

同时核对了 2.8.3.post2 源码签名，nanovllm 使用的两个 API 均受支持：

- `flash_attn_varlen_func(..., block_table=...)`（prefix-cache prefill）
- `flash_attn_with_kvcache(..., cache_seqlens=..., block_table=...)`（decode）

安装方式为 `pip install --no-deps <wheel>`，随后单独安装 `einops`（wheel 唯一额外依赖是
`einops` 和已满足的 `torch`），避免 pip 触碰 torch。

### 2.3 为什么没有安装 CUDA Toolkit

实测证据：

1. Triton 3.1.0 自带 `ptxas` / `cuobjdump` / `nvdisasm`，Triton kernel 不需要系统 nvcc。
2. torch 2.5.1+cu124 自带 `libcudart.so.12` 以及 cublas/cudnn/nccl 等全部 runtime 库。
3. WSL 提供 `/usr/lib/wsl/lib/libcuda.so.1` 驱动接口。
4. nano-vllm 是纯 Python 项目，没有 `.cu` / `.cpp` / `setup.py` / CMake CUDA 扩展。
5. FlashAttention 使用预编译 wheel，安装和运行都不需要 nvcc。

因此安装 CUDA Toolkit 没有收益，反而会引入 GCC 13.3 与 CUDA 12.4 的编译器兼容风险。
`nvcc` 仍然不存在，这是**预期状态**，不影响当前功能。

---

## 3. 分阶段执行记录

### 阶段 1：环境诊断

发现：

- Python 3.11.18、torch 2.5.1+cu124、triton 3.1.0、numpy 2.4.6 正常。
- `transformers`、`xxhash`、`ninja`、`flash_attn` 未安装。
- `packaging 26.3` 已存在。
- `nvcc` 不存在，`CUDA_HOME` 为空，`torch.utils.cpp_extension.CUDA_HOME=None`。
- GCC/G++ 13.3.0，CMake 3.28.3，系统 ninja 1.11.1。
- 关键：`torch._C._GLIBCXX_USE_CXX11_ABI == False`。
- GPU 当前被 Windows 桌面占用约 1–2.7 GiB（随时间变化）。

### 阶段 2：普通 Python 依赖

执行：

```bash
python -m pip install "transformers==4.57.6" xxhash ninja
```

新增版本：

```
transformers 4.57.6, tokenizers 0.22.2, huggingface_hub 0.36.2,
safetensors 0.8.0, xxhash 4.1.0, ninja 1.13.2,
regex 2026.11.15, pyyaml 6.0.3, tqdm 4.70.1, requests 2.34.2 等
```

验证：

- 全部模块 import 成功。
- `xxhash.xxh64("nano-vllm") = 06d3be68ddfb6951`。
- `ninja --version` 返回 1.13.2。
- **torch / triton / numpy 版本与安装前完全一致**（见 `logs/freeze-before-phase2.txt` 与 `freeze-after-phase2.txt` 的 diff）。

### 阶段 3：CUDA Toolkit 评估

见 2.3。结论：跳过安装。

### 阶段 4：FlashAttention

- 下载 wheel，校验 SHA-256，与官方 digest 一致。
- 安装 `einops 0.8.2` + wheel（`--no-deps`）。
- 运行 `tests/test_flash_attn.py`，覆盖三条实际调用路径，与 PyTorch 参考实现对比：

| 路径 | max abs error | 结果 |
|---|---|---|
| varlen dense（普通 prefill） | 0.00098 | PASS |
| varlen paged（prefix-cache prefill） | 0.00024 | PASS |
| decode paged（KV cache decode） | 0.00012 | PASS |

日志：`logs/phase4-flash-attn-gpu-test.log`

### 阶段 5：nano-vllm editable 安装

执行：

```bash
cd /home/dev/workspace/nano-vllm
python -m pip install -e .
```

结果：`nano-vllm 0.2.0` editable 安装成功，依赖全部已满足，没有升级/重装 torch。
`pip freeze` 将该安装记录为
`-e git+https://github.com/GeeeekExplorer/nano-vllm.git@bb823b3...#egg=nano_vllm`，
commit 固定，可复现。

验证：

- 从仓库外 `import nanovllm`，解析到 `/home/dev/workspace/nano-vllm/nanovllm/__init__.py`。
- `from nanovllm import LLM, SamplingParams` 成功。
- Triton GPU 测试：add kernel 误差 0，softmax kernel 误差 7.45e-09，ALL PASS。
- `git status --porcelain` 仍为空。

日志：`logs/phase5-nanovllm-install.log`、`logs/phase5-triton-gpu-test.log`

### 阶段 6：下载模型与推理

模型下载：

```bash
HF_HOME=/home/dev/huggingface/.cache \
hf download Qwen/Qwen3-0.6B --local-dir /home/dev/huggingface/Qwen3-0.6B
```

- 10 个文件，约 1.5 GiB，耗时约 6 分钟。
- `config.json` 解析正常：qwen3，28 层，hidden 1024，16 q-heads / 8 kv-heads，
  head_dim 128，bf16，vocab 151936。
- Tokenizer 与 chat template 正常。

`example.py` 实跑（`enforce_eager=True`）：

- 退出码 0，墙钟 29.42 s（含模型加载、warmup、2 个请求各最多 256 token）。
- 进程峰值 RSS 2.296 GB。
- 两个 prompt 均生成连贯回复（含 Qwen3 `think` 块），说明模型加载、prefill、
  decode、KV cache 全链路正常。

日志：`logs/phase6-model-download.log`、`logs/phase6-example-run.log`

### 阶段 7：性能验证

脚本：`bench/phase7_bench.py`，结果 JSON：
`results/phase7-eager.json`、`results/phase7-graph.json`。

测试条件：

- Qwen3-0.6B，单卡，tensor_parallel_size=1，max_model_len=4096。
- eager 模式 `gpu_memory_utilization=0.9`；
  graph 模式 `gpu_memory_utilization=0.8`（为 CUDA graph 预留显存）。
- 单请求：128 token 输入 / 128 token 输出；长请求：600 输入 / 300 输出。
- 多请求：32 条，输入 100–512 token，输出 64–192 token，共 4098 输出 token。
- TTFT 由逐步驱动 `LLMEngine.step()` 测得；端到端吞吐由一次 `generate()` 测得。

| 指标 | eager (0.9) | CUDA graph (0.8) |
|---|---|---|
| 模型加载时间 | 3.5–4.6 s | 10.7–12.0 s（含 40 个 graph capture） |
| KV cache blocks | 163 | 133 |
| KV cache 大小 | 4.457 GiB | 3.637 GiB |
| KV cache 容量 | 41,728 tokens | 34,048 tokens |
| 单请求 TTFT（128 tok 输入） | 29.6–45.3 ms | 53.3–59.9 ms |
| decode 单步耗时 | 21.1–22.2 ms | 8.1–8.3 ms |
| 单请求端到端（128 输出） | 2.96 s / 43–44 tok/s | 0.94 s / 135 tok/s |
| 长请求 600 入 / 300 出 | 6.73–7.12 s / 约 42–45 tok/s | 2.35 s / 约 128 tok/s |
| Prefix cache 命中 | 512 tokens（2 blocks） | 512 tokens（2 blocks） |
| 32 请求吞吐 | 607–667 tok/s | **1447 tok/s** |
| 进程峰值 torch 分配 | 5.835 GiB | 5.024 GiB |
| 运行后 nvidia-smi 占用 | 7879 / 8188 MiB | 7369 / 8188 MiB |

> 数值来自 2026-11-17 的两次完整运行（`logs/phase7-bench-*.log` 与
> `logs/revalidate-full-run.log`）。WSL2 与 Windows 共享同一块 GPU，
> 延迟和吞吐有约 10–20% 的 run-to-run 波动；KV cache 容量和显存占用是确定的。
> `results/phase7-*.json` 保存的是最近一次运行。

说明：

- graph 模式的单流 decode 从约 43 tok/s 提升到约 136 tok/s，32 请求吞吐与
  README 在 RTX 4070 Laptop 上报告的 1434 tok/s 基本一致。
- 单流 eager 模式受 Python / kernel launch 开销限制；批量吞吐主要受 GPU 计算限制。
- eager 0.9 模式加载后仅剩约 0.39 GiB 空闲显存，比较激进；
  日常使用建议 graph 模式并用 0.8，或关闭占用 GPU 的 Windows 应用。
- Prefix cache 只缓存完整且非末尾的 block；600-token prompt 命中 2 个 block
  （512 token），最后一个 block 不缓存，这是设计行为。

---

## 4. 功能验证结论

| 检查项 | 结论 | 证据 |
|---|---|---|
| 模型加载 | ✅ | `example.py` 与 benchmark 均成功加载 Qwen3-0.6B |
| Prefill | ✅ | TTFT 29.6 ms（128 tok, eager）/ 59.9 ms（graph） |
| Decode | ✅ | 单请求 128/300 token 输出完整，graph 下约 136 tok/s |
| KV Cache | ✅ | 分配 3.6–4.5 GiB；300-token 生成跨越 256-token block；decode 使用 paged `flash_attn_with_kvcache` |
| Prefix Cache | ✅ | 600-token prompt 实测命中 512 token |
| GPU 显存 | ✅ | 峰值 torch 分配 5.0–5.8 GiB，未 OOM |
| 单请求延迟 | ✅ | 见上表 |
| 多请求吞吐 | ✅ | 607 tok/s（eager）/ 1447 tok/s（graph） |
| Triton | ✅ | add / softmax kernel 实测通过 |
| FlashAttention | ✅ | 三条路径与 PyTorch 参考数值一致 |
| 可复现性 | ✅ | Git commit 固定，wheel SHA-256 固定，模型 revision 固定，脚本与 JSON 落盘 |

---

## 5. 复现方式

```bash
conda activate nano-vllm

# 一键重跑 FlashAttention / Triton / 两种 benchmark（在仓库根目录执行）
bash setup/run_validation.sh

# 单独跑官方示例
cd /home/dev/workspace/nano-vllm
HF_HOME=/home/dev/huggingface/.cache HF_HUB_OFFLINE=1 python example.py

# 查看两种模式汇总
python -I setup/bench/summarize_results.py
```

---

## 6. 注意事项 / 已知限制

1. **不要升级 torch 到 2.6+**，除非同时重新评估 flash-attn wheel 与 transformers 版本；
   当前组合经过实测。
2. **不要安装 transformers 5.x**：其声明的 torch 要求为 `>=2.6`。
3. 不要用 PyPI 的 `flash-attn` sdist 覆盖当前 wheel；那会触发源码编译并需要 CUDA Toolkit。
   重装时从 2.2 的 Release URL 下载 wheel 并使用 `--no-deps`。
4. 如果 Windows 桌面/游戏占用 GPU 显存较多，eager 0.9 可能因剩余显存不足而断言失败；
   降低 `gpu_memory_utilization`（例如 0.8）即可。
5. 当前未安装 CUDA Toolkit。若将来需要源码编译 CUDA 扩展，需要额外安装 CUDA 12.4 Toolkit；
   Ubuntu 24.04 的 GCC 13.3 可能超出 CUDA 12.4 官方支持范围，建议同时准备 gcc-12 或
   使用 `-allow-unsupported-compiler`，但当前环境不需要。
6. `pip freeze` 中 packaging 显示为 conda 的 `file:///home/conda/...` URL，属正常现象，
   不代表文件缺失。
7. 模型缓存目录：`/home/dev/huggingface/Qwen3-0.6B`；HF_HOME 建议设为
   `/home/dev/huggingface/.cache`。

---

## 7. 交付文件清单

| 路径 | 用途 |
|---|---|
| `VERSIONS.txt` | 完整版本清单、GPU/驱动、模型 sha256 |
| `MODEL.txt` | 模型 revision 与文件信息 |
| `INSTALL_RECORD.md` | 本文件 |
| `README.md` | 快速使用说明 |
| `run_validation.sh` | 一键重跑全部验证与 benchmark |
| `tests/test_flash_attn.py` | FlashAttention 三条路径数值测试 |
| `tests/test_triton.py` | Triton add/softmax kernel 测试 |
| `bench/phase7_bench.py` | 延迟/吞吐/显存/prefix cache benchmark |
| `bench/summarize_results.py` | 汇总 eager/graph JSON 为 Markdown 表格 |
| `logs/` | 各阶段原始日志 |
| `results/phase7-eager.json` | eager 模式原始结果 |
| `results/phase7-graph.json` | graph 模式原始结果 |
| `wheels/…whl` | 已验证的 FlashAttention wheel（244 MiB，未纳入仓库，来源见 2.2） |
