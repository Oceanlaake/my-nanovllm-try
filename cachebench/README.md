# cachebench：前缀缓存与调度的测量工具（W5）

用来回答一个问题：**某个调度策略到底把 KV cache 用得多好？** 先用原版 scheduler 跑出 baseline，W5 的新策略用同一套 workload 和指标对比。

`nanovllm/` 下的源码一行没改：`core.Instrument` 是在运行时包装 scheduler / block_manager **实例**上的方法来计数的。

## 怎么跑（WSL，nano-vllm 环境）

```bash
conda activate nano-vllm
cd /home/dev/workspace/nano-vllm

bash cachebench/run_baseline.sh          # baseline 矩阵：4 种 workload × {KV 充足, KV 紧张}，约 10–15 分钟
python cachebench/summarize.py           # 把 results/ 下所有结果汇成一张 markdown 表

# 单跑
python -I cachebench/run.py --workload shared --zipf 1.0 --num-blocks 48
python -I cachebench/run.py --workload shared --rate 8            # 在线模式，Poisson 到达
python -I cachebench/run.py --workload shared --scheduler mymod:MyScheduler   # 换调度器
```

结果写到 `cachebench/results/<tag>.json`。

## 在线到达（Poisson）

```bash
bash cachebench/run_poisson.sh           # shared × {全部 KV, 48 块} × rate {2,4,6,8}，加 multiturn 与 random 对照，约 20–25 分钟
python cachebench/summarize.py "" "*_r*" # 只看在线结果
```

- `random` / `shared`：`--rate` 是每秒到达的请求数。
- `multiturn`：`--rate` 是每秒开始的对话数；每轮结束后等 Exp(`--think`) 秒的"用户思考时间"再发下一轮。对话之间各走各的，有的历史很快会被再用、有的很久不用，比离线按轮同步更接近真实聊天服务。

## 块级 trace 与离线淘汰模拟器

- `--trace auto` 把块级事件写到 `cachebench/traces/<tag>.trace`（格式见 `trace.py`）。
- `cachebench/sim/` 是 C++ 写的离线模拟器：用同一份 trace 比较 LRU（nano-vllm 原版的精确复刻）、空白块优先、MRU、Belady（上限）。见 `sim/README.md`。
- `--cpu`：不加载模型，原版 scheduler/block_manager + 随机 token。**离线**（rate=0）的块计数和 GPU 完全一致，可以在没有 GPU 的机器上生成 trace、快速迭代调度器；在线 multiturn 用虚拟时钟：每步按 `cpu_engine.StepCost` 估计的 GPU 步时推进，命中率和抢占的趋势可用，时间类数字是估计值。其他负载的在线模式和时间指标在 CPU 下没有意义。

## 会话感知准入控制（multiturn 在线）

```bash
python -I cachebench/run.py --workload multiturn --rate 4 --think 0 --num-blocks 48 --max-active-convs 8
python cachebench/sweep_conv.py out.csv --N 0,8 --T 2,inf   # CPU 扫描
bash cachebench/run_conv.sh                                  # GPU 验证，约 30–40 分钟
pytest tests/admission
```

`--max-active-convs N`：最多 N 个会话占名额，0（默认）为原版行为。`--conv-timeout T`：空闲 T 秒后释放名额，默认不超时。`--no-end-hint`：不告诉调度器哪一轮是最后一轮。`--think 0`：轮次背靠背。`--warmup-s S`：正式计时前先跑不计入结果的预热批次，至少 S 秒，直到连续 3 批耗时相差不超过 3%（最多 4S 秒），预热情况和 GPU 频率、温度写进结果 JSON。结论见 `results/conv_admission.md`。

## Workload

| 名字 | 内容 | 用途 |
|---|---|---|
| `random` | 互不相同的随机 prompt | 对照组，命中率应为 0，用来确认插桩不影响吞吐 |
| `shared` | 8 段 1024 token 的共享 system prompt + 私有后缀，随机交错到达；`--zipf` 控制热门程度（0 = 均匀） | 共享前缀场景，FCFS 的难点所在 |
| `multiturn` | 16 个对话 × 6 轮，每轮 prompt = 上一轮 prompt + 上一轮输出 + 新用户消息 | decode 生成的块能否被下一轮复用 |

prompt 都是随机 token id，内容不影响 cache 行为；所有请求 `ignore_eos`，输出长度固定，不同调度器之间可比。

`--num-blocks N` 把可用 KV 块限制到 N（默认用满）。这样结果和显卡无关，也能人为制造 KV 紧张。4060 Laptop 在 `gpu_memory_utilization=0.8` 下大约 130 块 × 256 token。

## 指标

| 指标 | 含义 |
|---|---|
| `block_hit_rate` | 实际命中的块 / 可命中的块（每次 allocate 时，序列除最后一块外的满块） |
| `ideal_block_hit_rate` | 假设 cache **无限大**、请求顺序不变时的命中率。和实际命中率的差 = 被淘汰浪费掉的部分 |
| `same_step_dup_blocks` | 同一个 prefill step 里，内容相同的块被重复计算的次数。同一批进来的请求谁都还没登记 hash，所以无限大的 cache 也救不了，只能靠调度顺序 |
| `prefill_compute_ratio` | 实际 prefill 计算的 token / 提交的 prompt token。命中让它 < 1，抢占后重算让它变大，可能 > 1 |
| `preemptions` / `realloc_calls` | 抢占次数 / 被抢占后重新 prefill 的次数 |
| 吞吐 | 输出 token/s、总 token/s |
| `ttft_s` / `e2e_s` / `tpot_s` | 首 token 延迟 / 端到端延迟 / 每输出 token 时间。offline 模式下全部请求在 t=0 提交，TTFT 里包含排队时间 |

注意：被抢占的序列重新 allocate 时也会计入 hit 和 ideal，因为重算确实是真实开销。

## 读 baseline 时看什么

- **ideal − actual 大**：cache 装得下但被淘汰了，方向是淘汰顺序、抢占选谁。
- **dup blocks 多**：同一批里重复算前缀，方向是 prefill 准入顺序，比如同前缀的请求先放一个进来、后面的等它登记以后再命中。
- **prefill ratio > 1、抢占多**：KV 紧张时抢占代价大，方向是抢占时考虑重算成本。
- 做任何优化，都要同时看 TTFT p99，别为了命中率把某些请求饿死。

## 换成自己的调度器

`--scheduler pkg.mod:Class`，构造方式是 `Class(config)`。`config` 有 `max_num_seqs`、`max_num_batched_tokens`、`eos`、`kvcache_block_size`、`num_kvcache_blocks` 等字段。只要保留 `add / schedule / postprocess / preempt / is_finished` 接口，以及 `self.block_manager`（含 `allocate / hash_blocks`），插桩就能照常计数。
