"""Model-free engine: the real Scheduler/BlockManager, with random tokens instead of a model.

Cache behaviour depends only on which token sequences repeat and on output lengths (all requests
use ignore_eos), not on what the model would generate, so offline (rate=0) runs reproduce the
GPU runs' block counters while needing no GPU, torch or transformers. Timing numbers are meaningless.
"""
import os
import random
import sys
import types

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


class FakeEngine:
    def __init__(self, seed: int, vocab=(0, 10000)):
        self.rng = random.Random(seed + 1)
        self.vocab = vocab
        self.scheduler = None  # set by the caller, like run.py does for LLM

    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        token_ids = [self.rng.randrange(*self.vocab) for _ in seqs]
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        return [(q.seq_id, q.completion_token_ids) for q in seqs if q.is_finished], 0

    def is_finished(self):
        return self.scheduler.is_finished()
