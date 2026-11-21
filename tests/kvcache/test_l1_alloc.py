"""第 1 关：分配与释放。这一关不涉及前缀缓存：can_allocate 返回 0 或 -1，hash_blocks 可以先写成空函数。"""
from conftest import BS, Driver, make_seq, num_free


def test_fresh_manager_all_free():
    d = Driver(8)
    assert num_free(d.bm) == 8
    assert len(d.bm.used_block_ids) == 0


def test_num_blocks_boundaries():
    # 1 个 token、刚好满一块、多出 1 个 token，分别需要几块？
    for n_tokens, n_blocks in [(1, 1), (BS - 1, 1), (BS, 1), (BS + 1, 2), (2 * BS, 2), (2 * BS + 1, 3)]:
        d = Driver(8)
        seq = make_seq(range(100, 100 + n_tokens))
        assert d.admit(seq)
        assert len(seq.block_table) == n_blocks, f"{n_tokens} 个 token 应该占 {n_blocks} 块"
        assert num_free(d.bm) == 8 - n_blocks


def test_can_allocate_fresh_returns_zero():
    d = Driver(8)
    assert d.bm.can_allocate(make_seq(range(10))) == 0


def test_can_allocate_exact_fit_and_one_short():
    d = Driver(3)
    assert d.bm.can_allocate(make_seq(range(3 * BS))) == 0   # 刚好 3 块
    assert d.bm.can_allocate(make_seq(range(3 * BS + 1))) == -1  # 需要 4 块


def test_failed_admit_changes_nothing():
    d = Driver(2)
    a = make_seq(range(BS + 1))  # 2 块
    assert d.admit(a)
    b = make_seq(range(500, 501))
    assert not d.admit(b)  # Driver 内部会检查 can_allocate 没有改状态
    assert b.block_table == []
    assert num_free(d.bm) == 0


def test_two_seqs_get_disjoint_blocks():
    d = Driver(8)
    a, b = make_seq(range(0, 2 * BS)), make_seq(range(500, 500 + 2 * BS + 1))
    assert d.admit(a) and d.admit(b)
    assert not set(a.block_table) & set(b.block_table)
    assert num_free(d.bm) == 8 - 2 - 3


def test_deallocate_returns_everything():
    d = Driver(8)
    seq = make_seq(range(3 * BS))
    d.admit(seq)
    d.release(seq)  # Driver 检查 block_table 清空、num_cached_tokens 归零
    assert num_free(d.bm) == 8
    assert len(d.bm.used_block_ids) == 0


def test_prefill_writes_land_in_own_blocks():
    d = Driver(8)
    seq = make_seq(range(2 * BS + 3))
    d.admit(seq)
    d.prefill(seq)  # 影子 KV cache 会验证每个位置写到了正确的块
    assert seq.num_cached_tokens == 2 * BS + 3
    assert len(seq) == 2 * BS + 4  # prefill 结束后多了一个生成的 token


def test_chunked_prefill_keeps_blocks():
    d = Driver(8)
    seq = make_seq(range(3 * BS + 1))
    d.admit(seq)
    table = list(seq.block_table)
    d.prefill(seq, chunk=BS + 2)
    assert seq.num_cached_tokens == BS + 2
    assert seq.block_table == table, "分块 prefill 中间不应该改动 block_table"
    d.prefill(seq, chunk=BS + 2)
    d.prefill(seq)
    assert seq.num_cached_tokens == 3 * BS + 1


def test_many_cycles_no_leak():
    d = Driver(5)
    for i in range(50):
        seq = make_seq(range(i * 100, i * 100 + (i % (5 * BS)) + 1))
        assert d.admit(seq), f"第 {i} 轮分配失败——前面的轮次泄漏了 block？"
        d.prefill(seq)
        d.release(seq)
    assert num_free(d.bm) == 5
