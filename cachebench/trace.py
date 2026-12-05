"""Block-level event trace for the offline cache simulator (cachebench/sim).

Tracer wraps the block manager of a scheduler instance (nothing under nanovllm/ is modified)
and writes one event per line, in the exact order the real system performs them:

    # capacity <num_blocks> block_size <block_size>
    Q <step> <seq> <k> <h_1> ... <h_k>                           request entered the waiting queue (scheduler.add);
                                                                 its lookup chain is already known here
    A <step> <seq> <nblocks> <real_cached> <k> <h_1> ... <h_k>   allocate: lookup chain of the first
                                                                 k = nblocks-1 full blocks, then take nblocks
    P <step> <seq>                                               may_append took one new block
    H <step> <seq> <start> <k> <h_1> ... <h_k>                   blocks start..start+k-1 of seq got content
    R <step> <seq>                                               deallocate (finish or preempt)

<step> counts schedule() calls (informational). Hashes are the block manager's own uint64 chain
hashes. <real_cached> is how many blocks the real block manager reused at that allocate; the
simulator's exact-replica policy must reproduce it event by event.
"""
from cachebench.core import chain_hashes


class Tracer:
    def __init__(self, scheduler, block_size: int, path: str):
        self.s, self.bm, self.bs = scheduler, scheduler.block_manager, block_size
        self.f = open(path, "w")
        self.step = 0
        self.f.write(f"# capacity {len(self.bm.blocks)} block_size {block_size}\n")
        self._wrap()

    def close(self):
        self.f.close()

    def _w(self, *xs):
        self.f.write(" ".join(map(str, xs)) + "\n")

    def _wrap(self):
        s, bm, bs = self.s, self.bm, self.bs

        orig_add = s.add
        def add(seq):
            k = max(seq.num_blocks - 1, 0)
            self._w("Q", self.step, seq.seq_id, k, *chain_hashes(seq.token_ids, bs, k))
            return orig_add(seq)
        s.add = add

        orig_sched = s.schedule
        def schedule():
            self.step += 1
            return orig_sched()
        s.schedule = schedule

        orig_alloc = bm.allocate
        def allocate(seq, num_cached_blocks):
            k = max(seq.num_blocks - 1, 0)
            hs = chain_hashes(seq.token_ids, bs, k)
            r = orig_alloc(seq, num_cached_blocks)
            self._w("A", self.step, seq.seq_id, seq.num_blocks, num_cached_blocks, k, *hs)
            return r
        bm.allocate = allocate

        orig_append = bm.may_append
        def may_append(seq):
            n = len(seq.block_table)
            r = orig_append(seq)
            if len(seq.block_table) > n:
                self._w("P", self.step, seq.seq_id)
            return r
        bm.may_append = may_append

        orig_hash = bm.hash_blocks
        def hash_blocks(seq):
            start = seq.num_cached_tokens // bs
            end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // bs
            r = orig_hash(seq)
            if end > start:
                hs = [bm.blocks[seq.block_table[i]].hash for i in range(start, end)]
                self._w("H", self.step, seq.seq_id, start, end - start, *hs)
            return r
        bm.hash_blocks = hash_blocks

        orig_dealloc = bm.deallocate
        def deallocate(seq):
            r = orig_dealloc(seq)
            self._w("R", self.step, seq.seq_id)
            return r
        bm.deallocate = deallocate
