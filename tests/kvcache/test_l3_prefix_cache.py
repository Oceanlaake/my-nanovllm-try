"""第 3 关：前缀缓存（ref_count、hash 链、hash_blocks、释放后复用、驱逐）。

can_allocate(seq) 返回"可以直接复用的块数"，空间不够返回 -1。
所有命中都会经过影子 KV cache 校验：命中的块里必须确实是这些 token。
"""
import pytest

import conftest
from conftest import BS, Driver, make_seq, num_free

P2 = list(range(2 * BS + 1))  # 两个满块 + 1 个 token


def test_identical_prompt_shares_full_blocks():
    d = Driver(10)
    a = make_seq(P2)
    d.run(a, 0)
    b = make_seq(P2)
    assert d.bm.can_allocate(b) == 2
    assert d.admit(b)  # Driver 会检查 ref_count == 共享它的序列数
    assert b.block_table[:2] == a.block_table[:2]
    assert b.block_table[2] != a.block_table[2]
    assert b.num_cached_tokens == 2 * BS
    d.prefill(b)  # 只需要算最后 1 个 token
    assert b.num_cached_tokens == 2 * BS + 1


def test_last_block_never_hit_even_if_full():
    """prompt 正好填满 2 块时只复用 1 块——想想为什么。"""
    d = Driver(10)
    d.run(make_seq(range(2 * BS)), 0)
    assert d.bm.can_allocate(make_seq(range(2 * BS))) == 1


def test_hash_is_chained_over_prefix():
    d = Driver(10)
    x = list(range(500, 500 + BS))
    d.run(make_seq(list(range(BS)) + x + [7]), 0)
    # 第 2 块内容一样但前缀不同：不能命中
    assert d.bm.can_allocate(make_seq(list(range(50, 50 + BS)) + x + [7])) == 0
    # 把 x 放到开头：token 一样，但 KV 是在不同上下文下算的，不能命中
    assert d.bm.can_allocate(make_seq(x + [7])) == 0
    # 第 1 块一样、第 2 块不同：只命中 1 块
    assert d.bm.can_allocate(make_seq(list(range(BS)) + list(range(600, 600 + BS)) + [7])) == 1


def test_shared_blocks_do_not_consume_free_blocks():
    d = Driver(4)
    d.run(make_seq(P2), 0)  # 占 3 块，剩 1 块
    b = make_seq(P2)
    assert d.bm.can_allocate(b) == 2, "2 块共享 + 1 块新分配，剩余 1 块足够"
    assert d.admit(b)
    assert num_free(d.bm) == 0


def test_release_one_sharer_keeps_shared_blocks():
    d = Driver(10)
    a, b = make_seq(P2), make_seq(P2)
    d.run(a, 0)
    d.admit(b)
    d.prefill(b)
    free_before = num_free(d.bm)
    d.release(a)
    assert num_free(d.bm) == free_before + 1, "只有 a 独占的那 1 块应该被释放"
    for _ in range(2 * BS):
        assert d.decode(b)  # b 继续正常工作


def test_decode_filled_blocks_become_reusable():
    d = Driver(10)
    a = make_seq(range(BS + 1))
    d.run(a, 2 * BS)  # decode 把第 2、3 块填满并算完
    assert a.num_cached_tokens >= 3 * BS
    b = make_seq(a.token_ids[: 3 * BS + 1])
    assert d.bm.can_allocate(b) == 3


def test_chunked_prefill_hashes_progressively():
    d = Driver(10)
    a = make_seq(range(3 * BS + 1))
    d.admit(a)
    probe = lambda: d.bm.can_allocate(make_seq(range(3 * BS + 1)))
    assert probe() == 0, "还没算过的块不能被命中"
    d.prefill(a, chunk=BS + 2)
    assert probe() == 1, "第 1 块已算完，第 2 块只算了一半"
    d.prefill(a, chunk=BS)
    assert probe() == 2
    d.prefill(a)
    assert probe() == 3


def test_freed_cached_blocks_are_resurrected():
    d = Driver(10)
    a = make_seq(P2)
    d.run(a, 0)
    old = list(a.block_table)
    d.release(a)
    assert num_free(d.bm) == 10
    b = make_seq(P2)
    assert d.bm.can_allocate(b) == 2
    d.admit(b)  # 影子 KV cache 会验证复活块里的内容
    assert b.block_table[:2] == old[:2]
    assert num_free(d.bm) == 10 - 3


def test_resurrected_blocks_still_cost_free_blocks():
    d = Driver(4)
    d.run(make_seq(P2), 0)  # 3 块
    d.release(d.active[0])
    d.admit(make_seq([900]))
    d.admit(make_seq([901]))
    assert num_free(d.bm) == 2
    # P2 的块都没有被任何活跃序列使用：就算还有缓存，3 块也都得从空闲池里拿
    assert d.bm.can_allocate(make_seq(P2)) == -1


def test_evicted_block_is_not_hit():
    d = Driver(3)
    d.run(make_seq(P2), 0)
    d.release(d.active[0])
    other = make_seq(range(700, 700 + 2 * BS + 1))
    d.run(other, 0)  # 必须复用全部 3 个块，覆盖原来的内容
    d.release(other)
    a2 = make_seq(P2)
    assert d.bm.can_allocate(a2) == 0, "原来的块已被覆盖，不能再命中"
    assert d.admit(a2)
    d.prefill(a2)


def test_preempted_seq_hits_its_own_blocks():
    d = Driver(10)
    a = make_seq(range(BS + 1))
    d.run(a, 2 * BS)  # len = 3BS+2，前 3 块已算完
    d.release(a)  # 抢占
    assert d.admit(a)
    assert a.num_cached_tokens == 3 * BS
    d.prefill(a)
    d.decode(a)


def test_many_sharers_ref_count():
    d = Driver(20)
    seqs = [make_seq(P2) for _ in range(5)]
    for s in seqs:
        d.admit(s)
        d.prefill(s)
    assert len({tuple(s.block_table[:2]) for s in seqs}) == 1
    for s in seqs[:-1]:
        d.release(s)
    for _ in range(BS):
        d.decode(seqs[-1])


def test_hash_collision_falls_back_to_token_compare(monkeypatch):
    """可选：如果你的实现有 BlockManager.compute_hash，就把它换成常数，模拟所有块哈希碰撞。"""
    if not hasattr(conftest.BlockManager, "compute_hash"):
        pytest.skip("实现里没有 BlockManager.compute_hash，跳过碰撞测试")
    monkeypatch.setattr(conftest.BlockManager, "compute_hash",
                        staticmethod(lambda token_ids, prefix=-1: 42))
    d = Driver(10)
    d.run(make_seq(P2), 0)
    b = make_seq(range(300, 300 + 2 * BS + 1))
    assert d.bm.can_allocate(b) == 0, "hash 相同但 token 不同，不能当作命中"
    d.admit(b)
    d.prefill(b)


def test_reused_block_forgets_its_old_identity():
    """一个块被重新分配后，它旧的 hash 登记必须失效。否则它装着相同 token、但上下文不同的 KV 时会被错误命中。"""
    a_blk, x_blk = list(range(BS)), list(range(500, 500 + BS))
    d = Driver(6)
    a = make_seq(a_blk + x_blk)
    d.run(a, 0)  # 登记了 [a] 和 [a][x]
    s = make_seq(a_blk + [7])
    d.admit(s)  # s 共享 a 的第 1 块，让它一直保持有效
    d.release(a)  # a 的第 2 块（装着 [a] 上下文下的 x）回到空闲池
    b = make_seq(x_blk * 4)  # 正好用光 4 个空闲块，每块都是 x，但上下文都不是 [a]
    d.run(b, 0)
    d.release(b)
    c = make_seq(a_blk + x_blk + [9])
    assert d.bm.can_allocate(c) == 1, "第 2 块装的是另一个上下文下的 x，不能命中"
    assert d.admit(c)
