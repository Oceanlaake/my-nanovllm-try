"""Conversation-aware admission control. No torch / GPU needed:  pytest tests/admission"""
import math
import os
import random
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from cachebench.cpu_engine import FakeEngine, install_stubs  # noqa: E402
install_stubs()
from cachebench import workloads as W  # noqa: E402
from cachebench.core import Instrument, drive_sessions  # noqa: E402
from nanovllm.engine.conv_scheduler import ConvAdmissionScheduler  # noqa: E402
from nanovllm.engine.scheduler import Scheduler  # noqa: E402
from nanovllm.engine.sequence import Sequence  # noqa: E402
from nanovllm.sampling_params import SamplingParams  # noqa: E402


def make(N, T=math.inf, cls=ConvAdmissionScheduler, blocks=48):
    s = cls(SimpleNamespace(max_num_seqs=512, max_num_batched_tokens=16384, eos=-1, kvcache_block_size=256,
                            num_kvcache_blocks=blocks, max_active_convs=N, conv_timeout=T))
    s.now = 0.0
    s.clock = lambda: s.now
    return s


def req(cid, last=False, n=300, out=2):
    seq = Sequence([random.randrange(10000) for _ in range(n)], SamplingParams(max_tokens=out, ignore_eos=True))
    seq.conv_id, seq.conv_last = cid, last
    return seq


def finish_all(s):
    while s.has_runnable():
        seqs, is_prefill = s.schedule()
        s.postprocess(seqs, [1] * len(seqs), is_prefill)


def test_cap_and_fifo():
    s = make(2)
    qs = [req(i, last=True) for i in range(4)]
    for q in qs:
        s.add(q)
    seqs, _ = s.schedule()
    assert seqs == qs[:2] and list(s.gated) == qs[2:]
    s.postprocess(seqs, [1, 1], True)
    seqs, is_prefill = s.schedule()
    s.postprocess(seqs, [1, 1], is_prefill)  # both conversations end
    assert s.schedule()[0] == qs[2:]


def test_slot_is_held_between_turns():
    s = make(1)
    s.add(req("a"))
    finish_all(s)
    s.add(req("b"))
    s.now = 1e6
    assert not s.has_runnable() and not s.is_finished()  # b waits although the GPU is idle
    a2 = req("a", last=True)
    s.add(a2)  # arrives after b but owns the slot
    assert s.schedule()[0] == [a2]


def test_timeout_counts_from_end_of_turn_and_returning_conversation_requeues():
    s = make(1, T=5)
    s.add(req("a"))
    s.now = 100  # long-running turn: must not time out while in flight
    assert s.has_runnable()
    finish_all(s)
    b = req("b")
    s.add(b)
    s.now = 104.9
    assert not s.has_runnable()
    s.now = 105
    assert s.has_runnable() and s.conv_timeouts == 1
    a2 = req("a")
    s.add(a2)
    assert list(s.gated) == [a2]


def test_parallel_requests_of_one_conversation_share_a_slot():
    s = make(1)
    qs = [req("a"), req("b"), req("a")]
    for q in qs:
        s.add(q)
    assert s.schedule()[0] == [qs[0], qs[2]]


def test_requests_without_conversation_bypass_the_gate():
    s = make(1)
    s.add(req("a"))
    s.add(req("b"))
    plain = req(None)
    s.add(plain)
    assert plain in s.schedule()[0]


def run(cls, N, T=math.inf, hint=True, seed=0, think=2.0, rate=2.0, check=None):
    Sequence.counter = iter(range(10**9))
    rng = random.Random(seed)
    e = FakeEngine(seed)
    e.scheduler = make(N, T, cls)
    e.scheduler.clock = e.clock
    log = []
    orig = e.scheduler.schedule
    def schedule():
        seqs, p = orig()
        log.append((round(e.clock(), 9), p, [(q.seq_id, q.num_cached_tokens, tuple(q.block_table)) for q in seqs]))
        if check:
            check(e.scheduler)
        return seqs, p
    e.scheduler.schedule = schedule
    inst = Instrument(e.scheduler, 256, e.clock)
    mt = W.MultiTurn(rng, 16, 6, 512, (64, 128), 128)
    wall = drive_sessions(e, mt, rate, think, rng, end_hint=hint, clock=e.clock, sleep=e.clock.sleep)
    return log, inst.summary(wall), e.scheduler


@pytest.mark.parametrize("think", [0.0, 2.0])
def test_off_is_step_by_step_identical_to_original(think):
    a = run(Scheduler, 0, think=think)
    b = run(ConvAdmissionScheduler, 0, think=think)
    assert a[0] == b[0] and a[1] == b[1]


def test_n_at_least_all_conversations_equals_original():
    a, b = run(Scheduler, 0), run(ConvAdmissionScheduler, 16)
    assert a[0] == b[0] and a[1] == b[1]


@pytest.mark.parametrize("N", [1, 4, 7])
@pytest.mark.parametrize("T,hint", [(math.inf, True), (0, True), (1, True), (1, False)])
@pytest.mark.parametrize("think", [0.0, 2.0])
def test_invariants_on_full_workload(N, T, hint, think):
    def check(s):
        live = {q.conv_id for q in list(s.waiting) + list(s.running)}
        assert len(s.in_flight) <= N
        assert live == {c for c, n in s.in_flight.items() if n > 0}
        assert set(s.idle_since) == {c for c, n in s.in_flight.items() if n == 0}
        assert not {q.conv_id for q in s.gated} & set(s.in_flight)
    _, r, s = run(ConvAdmissionScheduler, N, T, hint, think=think, check=check)
    assert r["counters"]["output_tokens"] == 16 * 6 * 128  # nobody starves or gets lost
    assert r["conversations"]["count"] == 16
    assert not s.block_manager.used_block_ids and s.is_finished()
