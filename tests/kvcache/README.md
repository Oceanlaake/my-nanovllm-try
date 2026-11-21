# W2：从零重写 KV Cache Manager

你自己的实现写在 `nanovllm/engine/my_block_manager.py`，从空文件开始写。下面这些测试就是规格。

## 怎么跑

```bash
pip install pytest numpy xxhash          # 不需要 torch / GPU，Mac 上就能跑
pytest tests/kvcache/test_l1_alloc.py    # 一关一关地解锁
pytest tests/kvcache                     # 全部

# 确认测试本身没问题：用原版实现跑，应该全部通过
BM_IMPL=nanovllm.engine.block_manager pytest tests/kvcache
```

## 接口（建议先自己从 scheduler.py 推一遍，再来对照）

| 调用 | 谁调用、什么时候调用 | 约定 |
|---|---|---|
| `BlockManager(num_blocks, block_size)` | Scheduler 初始化 | |
| `can_allocate(seq) -> int` | prefill 前，序列还没有 block_table | 返回可复用的块数，放不下返回 `-1`。**不能修改任何状态** |
| `allocate(seq, num_cached_blocks)` | 紧接在 can_allocate 之后 | 填好 `seq.block_table`（长度等于 `seq.num_blocks`），并设置 `seq.num_cached_tokens` |
| `deallocate(seq)` | 序列结束，或者被抢占 | 清空 `block_table`，并把 `num_cached_tokens` 置 0 |
| `can_append(seq) -> bool` / `may_append(seq)` | decode 前；此时 `len(seq)` 里最后一个 token 的 KV 还没有算 | may_append 之后，block_table 要能装下最后这个 token |
| `hash_blocks(seq)` | postprocess 里，**在** `num_cached_tokens += num_scheduled_tokens` **之前** | 本轮计算让哪些块变满了，就登记哪些块 |

测试会读取的内部状态：`free_block_ids`（支持 len 和遍历）、`used_block_ids`、`blocks[i].ref_count`。
可选：如果你实现了 `BlockManager.compute_hash(token_ids, prefix=-1)`，就会额外运行哈希碰撞测试。
第 1、2 关的时候，`hash_blocks` 可以先写成 `pass`，`can_allocate` 只返回 0 或 -1。

## 每关先在纸上回答问题，再写代码

**L1 分配与释放**
- 一个 seq 需要几块？空闲块用什么数据结构存，为什么？
- allocate 能不能在只分配了一半的时候失败？怎么保证不会出现这种情况？

**L2 decode 追加**
- 分别写出 `len(seq) % block_size` 等于 0、1 和其他值时，需要做什么。
- 为什么要拆成 can_append 和 may_append 两个方法？（提示：看 scheduler 怎么用它们来做抢占。）

**L3 前缀缓存**
1. 为什么只登记满了的块？
2. 为什么一个块的 hash 要把它前面所有块的 hash 链进去？（`test_hash_is_chained_over_prefix`）
3. 为什么 prompt 的最后一块就算是满的，也不能命中？（`test_last_block_never_hit_even_if_full`）
4. ref_count 防止的是什么问题？
5. 一个块已经被释放、回到了空闲池，但它的 hash 还在，这时又被命中了，该怎么处理？它算不算占用一个空闲块？（`test_resurrected_blocks_still_cost_free_blocks`）
6. 空闲块被重新分配给别人以后，它原来的 hash 登记该怎么办？（`test_reused_block_forgets_its_old_identity`）
7. hash 碰撞了怎么办？

**L4 随机压力测试**：前三关的组合场景都会覆盖到。挂了的话，用失败的 seed 单独复现：`pytest tests/kvcache/test_l4_stress.py -k "12"`。

## 测试是怎么判断正确性的

`conftest.py` 里的 Driver 按 scheduler 的顺序调用你的实现，同时维护一份"影子 KV cache"：每个物理 slot 里记录的是"到这个位置为止的完整 token 前缀"。只要 block_table 指错了块、写进了被共享的块，或者命中了一个 token 相同但上下文不同的块，读出来的内容都会对不上。另外，每一步之后还会检查这些不变量：
free 和 used 两个集合不相交且合起来覆盖全部块；`ref_count` 等于引用这个块的活跃序列数；`ref_count > 0` 当且仅当这个块在 used 里。

## 规则

1. 闭卷写代码。卡住了只能看调用方（scheduler.py、model_runner.py）或者测试，不能看 `block_manager.py`。
2. 每关通过以后，再和原版 diff，把差异记到 `NOTES.md`，每条标注是"我的更差"、"等价"还是"我漏考虑了"。
3. L3 通过 48 小时后，把 L3 的代码删掉重写一次。
4. 全部通过以后，把 `scheduler.py` 里的 import 换成 `my_block_manager`，跑 W1 的 baseline，对比输出和吞吐。
