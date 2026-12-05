"""Synthetic workloads for prefix-cache experiments.

All prompts are random token ids (content does not matter for cache behaviour,
only which token sequences repeat). Every request uses ignore_eos, so output
lengths are fixed by max_tokens and runs are comparable across schedulers.
"""
from dataclasses import dataclass, field
import random

VOCAB = (0, 10000)  # same range as bench.py


@dataclass
class Req:
    prompt: list[int]
    max_tokens: int
    arrival: float = 0.0  # seconds after start; 0 = offline (all at once)
    tag: str = ""         # e.g. which shared prefix it uses


def rand_tokens(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(*VOCAB) for _ in range(n)]


def rand_len(rng: random.Random, lo_hi: tuple[int, int]) -> int:
    return rng.randint(lo_hi[0], lo_hi[1])


def random_requests(rng, n, prompt_len, out_len) -> list[Req]:
    """Control group: no sharing at all, hit rate should be ~0."""
    return [Req(rand_tokens(rng, rand_len(rng, prompt_len)), rand_len(rng, out_len), tag="rand")
            for _ in range(n)]


def shared_prefix_requests(rng, n, num_prefixes, prefix_len, suffix_len, out_len, zipf) -> list[Req]:
    """Each request = one of `num_prefixes` shared system prompts + a private suffix.

    Prefix popularity follows Zipf(zipf): 0 = uniform, larger = a few hot prefixes.
    Requests are interleaved in random order, which is the hard case for FCFS.
    """
    prefixes = [rand_tokens(rng, prefix_len) for _ in range(num_prefixes)]
    weights = [1.0 / (k + 1) ** zipf for k in range(num_prefixes)]
    reqs = []
    for _ in range(n):
        pid = rng.choices(range(num_prefixes), weights)[0]
        prompt = prefixes[pid] + rand_tokens(rng, rand_len(rng, suffix_len))
        reqs.append(Req(prompt, rand_len(rng, out_len), tag=f"p{pid}"))
    return reqs


def assign_poisson_arrivals(rng, reqs: list[Req], rate: float):
    """Online mode: requests arrive as a Poisson process with `rate` req/s."""
    t = 0.0
    for r in reqs:
        t += rng.expovariate(rate)
        r.arrival = t


@dataclass
class MultiTurn:
    """`conversations` chats, each `turns` rounds long.

    Turn k prompt = turn k-1 prompt + turn k-1 output + a new user message,
    so the whole previous turn (including generated tokens) is a reusable prefix.
    Offline (rate=0): rounds run one after another; within a round all conversations are
    submitted together. Online (rate>0): see core.drive_sessions, each conversation runs on its own
    clock (Poisson start, then think time between turns).
    """
    rng: random.Random
    conversations: int
    turns: int
    first_len: int
    user_len: tuple[int, int]
    out_len: int
    history: list[list[int]] = field(default_factory=list)

    def __post_init__(self):
        self.history = [rand_tokens(self.rng, self.first_len) for _ in range(self.conversations)]

    def max_total_len(self) -> int:
        return self.first_len + self.turns * (self.user_len[1] + self.out_len)

    def round_requests(self, turn: int) -> list[Req]:
        return [Req(list(h), self.out_len, tag=f"c{i}") for i, h in enumerate(self.history)]

    def feed_outputs(self, outputs: list[list[int]]):
        for i, out in enumerate(outputs):
            self.feed_one(i, out)

    def feed_one(self, i: int, out: list[int]):
        self.history[i] = self.history[i] + list(out) + rand_tokens(self.rng, rand_len(self.rng, self.user_len))
