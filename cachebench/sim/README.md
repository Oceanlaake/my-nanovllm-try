# Offline eviction-policy simulator

Replays a block-level trace from a real (or `--cpu`) cachebench run and asks: with the same
request schedule, how many prefix-cache hits would a different eviction policy have gotten?

```bash
# 1. traces (CPU is enough for offline workloads: counters match the GPU runs exactly)
python cachebench/run.py --workload multiturn --num-blocks 48 --cpu --trace cachebench/traces/multiturn_nb48.trace
# 2. simulate
cd cachebench/sim && make && ./sim ../traces/*.trace | column -s, -t
```

Files: `trace.h` (reader), `policy.h` (LRU / MRU / Belady), `cache.h` (BlockManager model), `main.cpp`.

Policies:
- `lru`: every free block goes through the policy. This is an exact replica of nanovllm's
  `free_block_ids` deque, and its `mismatches` column (allocates whose hit count differs from
  the real run) must be 0. That is the simulator's correctness check.
- `*+blank`: blocks with no reusable content are kept in a separate pool and used first, so the
  policy only chooses among blocks that still hold content.
- `belady`: evict the block looked up again furthest in the future. An offline upper bound for
  this schedule (approximate: chained hashes make a block useless once its parent is gone; ties
  go to the deepest block).

Limits: the request order is fixed to the traced run, so this measures eviction only, not
scheduling. A policy can need a few more blocks than the real cache had at a moment
(`overflow` / `peak_overflow`); those rows are slightly optimistic.
