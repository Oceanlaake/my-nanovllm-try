"""Conversation-aware admission control on top of the original Scheduler.

The admission unit is a conversation, not a request. A conversation takes one of
`max_active_convs` (N) slots when its first turn is admitted and keeps it between turns, so that
its history can stay in the prefix cache until the next turn comes back. The slot is released when
  - the conversation's last turn finishes (request marked `conv_last`), or
  - it has had no request in flight for `conv_timeout` (T) seconds.
Conversations without a slot wait, FIFO, in `gated`, in front of the original `waiting` queue.

Everything after the gate (prefill order, chunking, preemption, LRU eviction) is the original
Scheduler, unchanged. N = 0, or a request without `conv_id`, bypasses the gate completely.

Requests opt in through two plain attributes set on the Sequence: `conv_id` and `conv_last`.
"""
import math
import time
from collections import deque

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence


class ConvAdmissionScheduler(Scheduler):

    clock = staticmethod(time.perf_counter)  # replaceable, e.g. by a simulated clock

    def __init__(self, config):
        super().__init__(config)
        self.max_active_convs = getattr(config, "max_active_convs", 0)
        self.conv_timeout = getattr(config, "conv_timeout", math.inf)
        self.gated: deque[Sequence] = deque()
        self.in_flight: dict = {}   # active conv_id -> number of its requests now in waiting/running
        self.idle_since: dict = {}  # active conv_id with nothing in flight -> time its last turn finished
        self.conv_timeouts = 0      # slots taken back by T

    def is_finished(self):
        return super().is_finished() and not self.gated

    def add(self, seq: Sequence):
        cid = getattr(seq, "conv_id", None)
        if self.max_active_convs <= 0 or cid is None:
            super().add(seq)
            return
        self._expire()
        if cid in self.in_flight:
            self._enter(cid, seq)
        else:
            self.gated.append(seq)

    def has_runnable(self) -> bool:
        """False when every request left is behind the gate: schedule() must not be called then."""
        self._admit()
        return not super().is_finished()

    def schedule(self):
        self._admit()
        return super().schedule()

    def postprocess(self, seqs, token_ids, is_prefill):
        super().postprocess(seqs, token_ids, is_prefill)
        for seq in seqs:
            cid = getattr(seq, "conv_id", None)
            if not seq.is_finished or cid not in self.in_flight:
                continue
            self.in_flight[cid] -= 1
            if self.in_flight[cid] == 0:
                if getattr(seq, "conv_last", False):
                    del self.in_flight[cid]
                else:
                    self.idle_since[cid] = self.clock()

    def _enter(self, cid, seq: Sequence):
        self.in_flight[cid] = self.in_flight.get(cid, 0) + 1
        self.idle_since.pop(cid, None)
        self.waiting.append(seq)

    def _expire(self):
        now = self.clock()
        for cid in [c for c, t in self.idle_since.items() if now - t >= self.conv_timeout]:
            del self.idle_since[cid], self.in_flight[cid]
            self.conv_timeouts += 1

    def _admit(self):
        self._expire()
        kept = deque()
        while self.gated:
            seq = self.gated.popleft()
            # A conversation admitted by an earlier gated request lets its other requests through too.
            if seq.conv_id in self.in_flight or len(self.in_flight) < self.max_active_convs:
                self._enter(seq.conv_id, seq)
            else:
                kept.append(seq)
        self.gated = kept
