"""Instrumentation + request driver. No torch import here, so it can be unit-tested on CPU.

Instrument wraps methods on a *scheduler instance* (and its block_manager instance);
the source files under nanovllm/ are not modified. Any scheduler that keeps the same
interface (add / schedule / postprocess / preempt, block_manager.allocate / hash_blocks)
can be measured, which is how W5 policies will be compared against the original.
"""
import heapq
import random
import statistics
import time

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def chain_hashes(token_ids: list[int], block_size: int, n_blocks: int) -> list[int]:
    """Same chained hash as BlockManager, computed independently of any cache state."""
    hs, h = [], -1
    for i in range(n_blocks):
        h = BlockManager.compute_hash(token_ids[i * block_size:(i + 1) * block_size], h)
        hs.append(h)
    return hs


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, round(p / 100 * (len(xs) - 1))))
    return xs[k]


class Instrument:
    def __init__(self, scheduler, block_size: int):
        self.s = scheduler
        self.bs = block_size
        self.seen: set[int] = set()  # every full block ever computed = an infinite cache
        self.c = dict(
            prompt_tokens=0, output_tokens=0,
            alloc_calls=0, realloc_calls=0,       # realloc = re-prefill after preemption
            alloc_tokens=0,                       # tokens that needed KV at allocate time
            eligible_blocks=0,                    # full blocks that could be hit (last block excluded)
            hit_blocks=0,                         # actually reused
            ideal_hit_blocks=0,                   # would be reused with infinite cache, same order
            prefill_steps=0, decode_steps=0,
            prefill_tokens_computed=0, decode_tokens=0,
            preemptions=0,
            same_step_dup_blocks=0,               # redundant prefill of the same block within one step
        )
        self.arrival, self.first, self.done = {}, {}, {}
        self.n_out = {}
        self.preempted: set[int] = set()
        self._wrap()

    def _wrap(self):
        s, bm, c, bs = self.s, self.s.block_manager, self.c, self.bs

        orig_add = s.add
        def add(seq):
            self.arrival[seq.seq_id] = time.perf_counter()
            c["prompt_tokens"] += len(seq)
            return orig_add(seq)
        s.add = add

        orig_alloc = bm.allocate
        def allocate(seq, num_cached_blocks):
            elig = max(seq.num_blocks - 1, 0)
            ideal = 0
            for h in chain_hashes(seq.token_ids, bs, elig):
                if h not in self.seen:
                    break
                ideal += 1
            c["alloc_calls"] += 1
            c["realloc_calls"] += seq.seq_id in self.preempted
            c["alloc_tokens"] += len(seq)
            c["eligible_blocks"] += elig
            c["hit_blocks"] += num_cached_blocks
            c["ideal_hit_blocks"] += ideal
            return orig_alloc(seq, num_cached_blocks)
        bm.allocate = allocate

        orig_hash = bm.hash_blocks
        def hash_blocks(seq):
            start = seq.num_cached_tokens // bs
            end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // bs
            if end > start:
                self.seen.update(chain_hashes(seq.token_ids, bs, end)[start:end])
            return orig_hash(seq)
        bm.hash_blocks = hash_blocks

        orig_sched = s.schedule
        def schedule():
            seqs, is_prefill = orig_sched()
            if is_prefill:
                c["prefill_steps"] += 1
                c["prefill_tokens_computed"] += sum(q.num_scheduled_tokens for q in seqs)
                # Full blocks with identical content computed more than once in the SAME step:
                # nobody has registered them yet, so even an infinite cache cannot help.
                step_hashes = []
                for q in seqs:
                    start = q.num_cached_tokens // bs
                    end = (q.num_cached_tokens + q.num_scheduled_tokens) // bs
                    step_hashes += chain_hashes(q.token_ids, bs, end)[start:end]
                c["same_step_dup_blocks"] += len(step_hashes) - len(set(step_hashes))
            else:
                c["decode_steps"] += 1
                c["decode_tokens"] += len(seqs)
            return seqs, is_prefill
        s.schedule = schedule

        orig_preempt = s.preempt
        def preempt(seq):
            c["preemptions"] += 1
            self.preempted.add(seq.seq_id)
            return orig_preempt(seq)
        s.preempt = preempt

        orig_post = s.postprocess
        def postprocess(seqs, token_ids, is_prefill):
            r = orig_post(seqs, token_ids, is_prefill)
            now = time.perf_counter()
            for q in seqs:
                if q.num_completion_tokens >= 1 and q.seq_id not in self.first:
                    self.first[q.seq_id] = now
                if q.is_finished and q.seq_id not in self.done:
                    self.done[q.seq_id] = now
                    self.n_out[q.seq_id] = q.num_completion_tokens
                    c["output_tokens"] += q.num_completion_tokens
            return r
        s.postprocess = postprocess

    def summary(self, wall: float) -> dict:
        c = dict(self.c)
        ttft = [self.first[i] - self.arrival[i] for i in self.first]
        e2e = [self.done[i] - self.arrival[i] for i in self.done]
        tpot = [(self.done[i] - self.first[i]) / (self.n_out[i] - 1)
                for i in self.done if self.n_out[i] > 1 and i in self.first]
        r = lambda x: None if x is None else round(x, 4)
        eb = c["eligible_blocks"] or 1
        return {
            "counters": c,
            "wall_s": round(wall, 3),
            "output_throughput_tok_s": round(c["output_tokens"] / wall, 1),
            "total_throughput_tok_s": round((c["prompt_tokens"] + c["output_tokens"]) / wall, 1),
            "block_hit_rate": round(c["hit_blocks"] / eb, 4),
            "ideal_block_hit_rate": round(c["ideal_hit_blocks"] / eb, 4),
            # >1 means preemption made us recompute more than the prompts themselves
            "prefill_compute_ratio": round(c["prefill_tokens_computed"] / max(c["prompt_tokens"], 1), 4),
            "ttft_s": {"mean": r(statistics.mean(ttft)) if ttft else None,
                       "p50": r(pct(ttft, 50)), "p90": r(pct(ttft, 90)), "p99": r(pct(ttft, 99))},
            "e2e_s": {"mean": r(statistics.mean(e2e)) if e2e else None,
                      "p50": r(pct(e2e, 50)), "p99": r(pct(e2e, 99))},
            "tpot_s": {"mean": r(statistics.mean(tpot)) if tpot else None, "p99": r(pct(tpot, 99))},
        }


def drive(engine, reqs, temperature: float = 0.6):
    """Submit `reqs` (respecting .arrival) and step `engine` until all finish.

    `engine` needs .scheduler, .step(), .is_finished() — LLMEngine fits.
    Returns (outputs in request order, wall seconds).
    """
    order = sorted(range(len(reqs)), key=lambda k: reqs[k].arrival)
    sid2idx, outputs = {}, {}
    i = 0
    t0 = time.perf_counter()
    while i < len(order) or not engine.is_finished():
        now = time.perf_counter() - t0
        while i < len(order) and reqs[order[i]].arrival <= now:
            r = reqs[order[i]]
            seq = Sequence(r.prompt, SamplingParams(temperature=temperature, max_tokens=r.max_tokens, ignore_eos=True))
            sid2idx[seq.seq_id] = order[i]
            engine.scheduler.add(seq)
            i += 1
        if engine.is_finished():
            time.sleep(max(0.0, min(reqs[order[i]].arrival - now, 0.005)))
            continue
        out, _ = engine.step()
        for sid, toks in out:
            outputs[sid2idx[sid]] = toks
    return [outputs[k] for k in range(len(reqs))], time.perf_counter() - t0


def drive_sessions(engine, mt, start_rate: float, think_mean: float, rng: random.Random,
                   temperature: float = 0.6):
    """Online multi-turn: conversation i starts at a Poisson(start_rate) time; after each turn
    finishes, its next turn is submitted after an Exp(think_mean) "user think time".

    Unlike the offline rounds, conversations drift apart, so at any moment some histories are
    hot (their next turn is coming soon) and some are cold. Returns wall seconds.
    """
    pending, t = [], 0.0
    for i in range(mt.conversations):
        t += rng.expovariate(start_rate)
        heapq.heappush(pending, (t, i, 0))
    owner = {}  # seq_id -> (conversation, turn)
    t0 = time.perf_counter()
    while pending or not engine.is_finished():
        now = time.perf_counter() - t0
        while pending and pending[0][0] <= now:
            _, i, turn = heapq.heappop(pending)
            seq = Sequence(list(mt.history[i]), SamplingParams(temperature=temperature, max_tokens=mt.out_len, ignore_eos=True))
            owner[seq.seq_id] = (i, turn)
            engine.scheduler.add(seq)
        if engine.is_finished():
            time.sleep(max(0.0, min(pending[0][0] - now, 0.005)))
            continue
        out, _ = engine.step()
        done = time.perf_counter() - t0
        for sid, toks in out:
            i, turn = owner.pop(sid)
            mt.feed_one(i, toks)
            if turn + 1 < mt.turns:
                heapq.heappush(pending, (done + rng.expovariate(1.0 / think_mean), i, turn + 1))
    return time.perf_counter() - t0
