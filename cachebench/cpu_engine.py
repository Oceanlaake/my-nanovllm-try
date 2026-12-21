"""Model-free engine: the real Scheduler/BlockManager, with random tokens instead of a model.

Cache behaviour depends only on which token sequences repeat and on output lengths (all requests
use ignore_eos), not on what the model would generate, so offline (rate=0) runs reproduce the
GPU runs' block counters while needing no GPU, torch or transformers.

Online runs also depend on how long each step takes, so the engine keeps a virtual clock: every
step advances it by an estimated GPU step time (StepCost) and idle waiting advances it directly.
Arrivals, think times, timeouts and latencies then all live on that clock. They are estimates.
"""
import os
import random
import sys
import types
from dataclasses import dataclass

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def install_stubs():
    """Import nanovllm.engine.* without nanovllm/__init__ (torch) or nanovllm/config (transformers)."""
    if "nanovllm" in sys.modules:
        return
    pkg = types.ModuleType("nanovllm")
    pkg.__path__ = [os.path.join(REPO, "nanovllm")]
    sys.modules["nanovllm"] = pkg
    cfg = types.ModuleType("nanovllm.config")
    cfg.Config = type("Config", (), {})
    sys.modules["nanovllm.config"] = cfg


class VirtualClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, dt: float):
        self.now += max(dt, 1e-6)  # always move, so polling loops cannot spin forever


@dataclass
class StepCost:
    """Seconds per step on the RTX 4060 Laptop (Qwen3-0.6B, graph mode).

    Chosen to match the mean TPOT of the 12-14 GPU multiturn runs at 48 blocks (13.0 / 14.2 ms at
    rate 1 / 4); hit rate and preemptions were not fitted, so they serve as the check.
    """
    prefill_step: float = 0.0112
    prefill_token: float = 6.0e-5
    decode_step: float = 0.0072
    decode_seq: float = 0.00054
    scale: float = 1.0  # sensitivity checks: a faster / slower GPU

    def __call__(self, seqs, is_prefill: bool) -> float:
        if is_prefill:
            t = self.prefill_step + self.prefill_token * sum(q.num_scheduled_tokens for q in seqs)
        else:
            t = self.decode_step + self.decode_seq * len(seqs)
        return t * self.scale


class FakeEngine:
    def __init__(self, seed: int, vocab=(0, 10000), cost: StepCost | None = None):
        self.rng = random.Random(seed + 1)
        self.vocab = vocab
        self.clock = VirtualClock()
        self.cost = cost or StepCost()
        self.scheduler = None  # set by the caller, like run.py does for LLM

    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        self.clock.sleep(self.cost(seqs, is_prefill))
        token_ids = [self.rng.randrange(*self.vocab) for _ in seqs]
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        return [(q.seq_id, q.completion_token_ids) for q in seqs if q.is_finished], 0

    def is_finished(self):
        return self.scheduler.is_finished()
