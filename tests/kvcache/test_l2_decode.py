"""第 2 关：decode 时的追加（can_append / may_append）。

回忆 decode 时的时序：上一步 postprocess 已经 append_token，所以此刻 len(seq) 里
最后一个 token 还没有算 KV。may_append 要保证这个 token 有地方写。
"""
from conftest import BS, Driver, make_seq, num_free


def _prefilled(d, n_tokens, base=0):
    seq = make_seq(range(base, base + n_tokens))
    d.admit(seq)
    d.prefill(seq)
    return seq


def test_block_table_tracks_length_through_many_decodes():
    d = Driver(16)
    seq = _prefilled(d, BS - 2)
    for _ in range(5 * BS):
        assert d.decode(seq)  # Driver 检查 may_append 后 len(block_table) == seq.num_blocks
    assert len(seq.block_table) == seq.num_blocks


def test_new_block_only_when_crossing_boundary():
    d = Driver(16)
    seq = _prefilled(d, BS)  # prefill 后 len = BS+1，最后一个 token 落在第 2 块
    free0 = num_free(d.bm)
    d.decode(seq)
    assert num_free(d.bm) == free0 - 1, "len % block_size == 1 时需要新块"
    for _ in range(BS - 1):
        d.decode(seq)
    assert num_free(d.bm) == free0 - 1, "块没写满之前不应再分配"
    d.decode(seq)
    assert num_free(d.bm) == free0 - 2


def test_can_append_true_with_zero_free_when_not_crossing():
    d = Driver(1)
    seq = _prefilled(d, 1)  # len=2，仍在第 1 块
    assert num_free(d.bm) == 0
    assert d.bm.can_append(seq)
    for _ in range(BS - 1):
        assert d.decode(seq)
    # 现在 len == BS + 1，需要新块但没有空闲块
    assert len(seq) % BS == 1
    assert not d.bm.can_append(seq)


def test_can_append_needs_exactly_one_free_block():
    d = Driver(3)
    seq = _prefilled(d, BS)  # 占 1 块，len = BS+1
    other = make_seq(range(900, 901))
    d.admit(other)  # 再占 1 块，剩 1 块
    assert num_free(d.bm) == 1
    assert d.bm.can_append(seq)
    assert d.decode(seq)
    assert num_free(d.bm) == 0


def test_can_append_has_no_side_effects():
    d = Driver(4)
    seq = _prefilled(d, BS)
    before = d.snapshot()
    table = list(seq.block_table)
    for _ in range(3):
        d.bm.can_append(seq)
    assert d.snapshot() == before and seq.block_table == table


def test_preempt_then_readmit_from_scratch():
    """抢占 = deallocate 整条序列；之后重新 admit，再把 prompt+已生成的 token 全部 prefill 一遍。"""
    d = Driver(4)
    seq = _prefilled(d, BS + 1)
    for _ in range(BS):
        d.decode(seq)
    tokens = list(seq.token_ids)
    d.release(seq)
    assert num_free(d.bm) == 4
    assert seq.token_ids == tokens, "抢占不能丢失已生成的 token"
    assert d.admit(seq)
    d.prefill(seq)
    for _ in range(3):
        d.decode(seq)


def test_decode_interleaved_seqs():
    d = Driver(20)
    seqs = [_prefilled(d, n, base=i * 1000) for i, n in enumerate([1, BS, BS + 1, 2 * BS - 1])]
    for _ in range(2 * BS):
        for s in seqs:
            assert d.decode(s)
    for s in seqs:
        d.release(s)
    assert num_free(d.bm) == 20
