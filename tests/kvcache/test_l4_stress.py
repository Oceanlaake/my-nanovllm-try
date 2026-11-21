"""第 4 关：随机压力测试。按 scheduler 的规则（分块 prefill、decode、空间不足时抢占）随机跑很多步，
每一步都检查不变量和影子 KV cache。前三关都过了，这一关还挂的话，说明有某个组合场景没有考虑到。
失败时会打印 seed，可以用 pytest -k "seed" 单独复现。
"""
import random

import pytest

from conftest import BS, Driver, make_seq, num_free


def _random_prompt(rng, prefixes):
    p = list(rng.choice(prefixes))[: rng.randint(0, 3 * BS)]
    return p + [rng.randint(1, 50) for _ in range(rng.randint(1, 2 * BS))]


@pytest.mark.parametrize("seed", range(30))
def test_random_schedule(seed):
    rng = random.Random(seed)
    num_blocks = rng.randint(6, 16)
    d = Driver(num_blocks)
    prefixes = [[rng.randint(1, 50) for _ in range(3 * BS)] for _ in range(3)]
    waiting = []
    running = []
    max_len = (num_blocks - 1) * BS  # 保证单条序列总能装下

    for step in range(300):
        if rng.random() < 0.3:
            waiting.append(make_seq(_random_prompt(rng, prefixes)))

        # prefill 优先
        if waiting:
            seq = waiting[0]
            if not seq.block_table and not d.admit(seq):
                if not running:
                    pytest.fail(f"seed={seed} step={step}: 没有运行中的序列，单条序列也分配不下")
            else:
                if d.prefill(seq, chunk=rng.choice([None, 1, BS - 1, BS, BS + 1, 3 * BS])):
                    waiting.pop(0)
                    running.append(seq)
                continue

        # decode，空间不够时从队尾抢占
        for seq in list(running):
            if seq not in running:
                continue
            while not d.bm.can_append(seq):
                victim = running[-1]
                running.remove(victim)
                d.release(victim)
                waiting.insert(0, victim)
                if victim is seq:
                    break
            else:
                d.decode(seq)
                if len(seq) >= max_len or rng.random() < 0.05:
                    running.remove(seq)
                    d.release(seq)

    for seq in running + [s for s in waiting if s.block_table]:
        d.release(seq)
    assert num_free(d.bm) == num_blocks, f"seed={seed}: 全部释放后仍有 block 未归还"
