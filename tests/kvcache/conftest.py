"""
KV Cache Manager 分级测试的公共设施。

- 不会执行 nanovllm/__init__.py（那里会 import torch / flash_attn），所以在 Mac 上不装 GPU 依赖也能跑。
- 被测实现由环境变量 BM_IMPL 指定：
      默认       nanovllm.engine.my_block_manager      （你自己写的）
      参考实现   BM_IMPL=nanovllm.engine.block_manager  （原版，用来确认测试本身没问题）
- Driver 模拟 scheduler 对 BlockManager 的调用顺序，并维护一份"影子 KV cache"：
  每次模型"计算"了某些位置，就把 token id 写进对应的物理 slot；
  读取时检查 block_table 指向的物理 slot 里的内容和这条序列的 token 一致。
  这是最终的正确性标准：block_table 指错了块、共享块被别人覆盖，都会在这里暴露。
"""
import importlib
import os
import sys
import types
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _stub_pkg(name: str, path: Path):
    if name not in sys.modules:
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m


_stub_pkg("nanovllm", ROOT / "nanovllm")
_stub_pkg("nanovllm.engine", ROOT / "nanovllm" / "engine")

from nanovllm.engine.sequence import Sequence  # noqa: E402

IMPL = os.environ.get("BM_IMPL", "nanovllm.engine.my_block_manager")
try:
    BlockManager = importlib.import_module(IMPL).BlockManager
except ModuleNotFoundError as e:
    if e.name != IMPL:
        raise
    raise ImportError(f"找不到 {IMPL}：先创建 nanovllm/engine/my_block_manager.py，"
                      f"或用 BM_IMPL=nanovllm.engine.block_manager 跑原版") from None

BS = 4  # 测试用小 block，边界情况更容易覆盖


@pytest.fixture(autouse=True)
def small_block_size(monkeypatch):
    monkeypatch.setattr(Sequence, "block_size", BS)
    yield


def make_seq(tokens):
    return Sequence(list(tokens))


def num_free(bm) -> int:
    return len(bm.free_block_ids)


def default_gen(seq) -> int:
    # 下一个 token 只由"内容"决定：相同前缀的序列会生成相同的续写，便于测试 decode 产生的块被复用
    return 1000 + (sum(seq.token_ids) * 31 + len(seq)) % 997


class Driver:
    """按 scheduler.py 的调用顺序驱动 BlockManager，并在每步后检查不变量。"""

    def __init__(self, num_blocks: int, block_size: int = BS, gen=default_gen):
        self.bm = BlockManager(num_blocks, block_size)
        self.bs = block_size
        self.num_blocks = num_blocks
        self.gen = gen
        self.active: list[Sequence] = []   # 持有 block 的序列
        # block_id -> 每个 slot 里存的"KV"。真实的 KV 取决于该位置及之前的全部 token，
        # 所以这里存 token_ids[:pos+1] 的元组：只要上下文不同，哪怕 token 本身相同也算错
        self.physical: dict[int, list] = {}
        self.check()

    # ---------- 调度动作 ----------
    def admit(self, seq) -> bool:
        """对应 scheduler 里 can_allocate + allocate。返回是否成功。"""
        assert not seq.block_table
        before = self.snapshot()
        n = self.bm.can_allocate(seq)
        assert self.snapshot() == before, "can_allocate 不能修改任何状态"
        if n == -1:
            return False
        assert 0 <= n < seq.num_blocks, f"can_allocate 返回了非法的缓存块数 {n}"
        self.bm.allocate(seq, n)
        assert len(seq.block_table) == seq.num_blocks
        assert seq.num_cached_tokens == n * self.bs
        self.active.append(seq)
        self.check()
        self.check_read(seq, seq.num_cached_tokens)  # 命中的块里必须真的是这些 token
        return True

    def prefill(self, seq, chunk: int | None = None):
        """执行一次（可能是分块的）prefill 计算 + postprocess。返回 prefill 是否已全部完成。"""
        remaining = seq.num_tokens - seq.num_cached_tokens
        assert remaining > 0
        seq.num_scheduled_tokens = remaining if chunk is None else min(chunk, remaining)
        done = seq.num_scheduled_tokens == remaining
        self._compute_and_postprocess(seq, is_prefill=True)
        return done

    def decode(self, seq) -> bool:
        """一次 decode。空间不够返回 False（调用方决定是否抢占）。"""
        assert seq.num_cached_tokens == seq.num_tokens - 1
        if not self.bm.can_append(seq):
            return False
        self.bm.may_append(seq)
        assert len(seq.block_table) == seq.num_blocks, "may_append 之后 block_table 必须能装下最后一个 token"
        seq.num_scheduled_tokens = 1
        seq.is_prefill = False
        self.check()
        self._compute_and_postprocess(seq, is_prefill=False)
        return True

    def release(self, seq):
        """序列结束或被抢占：deallocate。"""
        self.bm.deallocate(seq)
        assert seq.block_table == [] and seq.num_cached_tokens == 0
        self.active.remove(seq)
        seq.is_prefill = True
        self.check()

    def run(self, seq, num_decode: int):
        """admit + 完整 prefill + 若干次 decode。"""
        assert self.admit(seq)
        self.prefill(seq)
        for _ in range(num_decode):
            assert self.decode(seq)

    # ---------- 影子 KV cache ----------
    def _compute_and_postprocess(self, seq, is_prefill):
        start = seq.num_cached_tokens
        end = start + seq.num_scheduled_tokens
        for pos in range(start, end):
            bid = seq.block_table[pos // self.bs]
            assert self.bm.blocks[bid].ref_count == 1, (
                f"位置 {pos} 要写入 block {bid}，但它被 {self.bm.blocks[bid].ref_count} 条序列共享——会破坏别人的 KV")
            self.physical.setdefault(bid, [None] * self.bs)[pos % self.bs] = tuple(seq.token_ids[: pos + 1])
        self.check_read(seq, end)
        # 下面照抄 scheduler.postprocess 的顺序
        self.bm.hash_blocks(seq)
        seq.num_cached_tokens += seq.num_scheduled_tokens
        seq.num_scheduled_tokens = 0
        if is_prefill and seq.num_cached_tokens < seq.num_tokens:
            self.check()
            return
        seq.append_token(self.gen(seq))
        self.check()

    def check_read(self, seq, upto):
        for pos in range(upto):
            bid = seq.block_table[pos // self.bs]
            got = self.physical.get(bid, [None] * self.bs)[pos % self.bs]
            want = tuple(seq.token_ids[: pos + 1])
            if got != want:
                where = "从未写入" if got is None else (
                    f"token 相同但上下文不同（前缀是 {list(got[:-1])[-6:]}...）" if got[-1] == want[-1]
                    else f"是 token {got[-1]}")
                raise AssertionError(
                    f"seq {seq.seq_id} 位置 {pos}: block_table 指向 block {bid}，该 slot {where}；"
                    f"应该是 token {want[-1]}")

    # ---------- 不变量 ----------
    def snapshot(self):
        return (tuple(self.bm.free_block_ids), tuple(sorted(self.bm.used_block_ids)),
                tuple(b.ref_count for b in self.bm.blocks))

    def check(self):
        bm = self.bm
        free_list = list(bm.free_block_ids)
        free, used = set(free_list), set(bm.used_block_ids)
        assert len(free_list) == len(free), "free_block_ids 里有重复的 block"
        assert not (free & used), f"block {free & used} 同时在 free 和 used 里"
        assert free | used == set(range(self.num_blocks)), "有 block 丢失了（既不 free 也不 used）"
        expected = Counter(bid for s in self.active for bid in s.block_table)
        for s in self.active:
            assert len(set(s.block_table)) == len(s.block_table), f"seq {s.seq_id} 的 block_table 有重复块"
        for bid in range(self.num_blocks):
            rc = bm.blocks[bid].ref_count
            assert rc == expected.get(bid, 0), f"block {bid} ref_count={rc}，但实际被 {expected.get(bid, 0)} 条序列引用"
            assert (bid in used) == (rc > 0), f"block {bid} ref_count={rc} 却{'在' if bid in used else '不在'} used 里"


@pytest.fixture
def driver():
    return Driver
