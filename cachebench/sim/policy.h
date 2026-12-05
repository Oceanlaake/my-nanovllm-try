// Eviction policies. A policy only decides WHICH free block to overwrite; all block state
// (contents, ref counts, hash index) lives in SimCache, which notifies the policy.
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

#include "trace.h"

class EvictionPolicy {
public:
    virtual ~EvictionPolicy() = default;
    // A block's ref count dropped to 0 (evictable=true) or a free block was reused by a hit (false).
    virtual void set_evictable(int block_id, uint64_t hash, bool evictable) = 0;
    // Pick a free block to overwrite at event index `now`, forget it, return its id (-1 if none).
    virtual int evict(long now) = 0;
    virtual std::string name() const = 0;
};

// Least recently freed first. With every free block (blank ones included) routed here this is
// exactly nano-vllm's free_block_ids deque: append on free, popleft on allocate, remove on hit.
class LRU : public EvictionPolicy {
public:
    void set_evictable(int block_id, uint64_t, bool evictable) override {
        if (evictable) {
            order_.push_back(block_id);
            pos_[block_id] = std::prev(order_.end());
        } else {
            auto it = pos_.find(block_id);
            order_.erase(it->second);
            pos_.erase(it);
        }
    }
    int evict(long) override {
        if (order_.empty()) return -1;
        int id = pop();
        return id;
    }
    std::string name() const override { return "lru"; }

protected:
    int pop(bool back = false) {
        int id = back ? order_.back() : order_.front();
        if (back) order_.pop_back(); else order_.pop_front();
        pos_.erase(id);
        return id;
    }
    std::list<int> order_;                                   // front = freed longest ago
    std::unordered_map<int, std::list<int>::iterator> pos_;  // block_id -> node in order_
};

// Most recently freed first: keeps old contents alive under cyclic reuse (multi-turn rounds).
class MRU : public LRU {
public:
    int evict(long) override { return order_.empty() ? -1 : pop(true); }
    std::string name() const override { return "mru"; }
};

// Belady/OPT: overwrite the block whose content is looked up again furthest in the future
// (or never). Needs the whole trace, so it is an offline upper bound for this access order.
// Not strictly optimal here: with chained hashes, losing a parent block makes its children
// unusable, which per-block OPT ignores. Blocks of one chain share their next use, so ties are
// broken toward the deepest block (evict the tail, keep the head).
class Belady : public EvictionPolicy {
public:
    explicit Belady(const Trace& t) {
        for (long i = 0; i < (long)t.events.size(); ++i)
            if (t.events[i].op == 'A')
                for (size_t d = 0; d < t.events[i].hashes.size(); ++d) {
                    uint64_t h = t.events[i].hashes[d];
                    uses_[h].push_back(i);
                    depth_[h] = (int)d;
                }
    }
    void set_evictable(int block_id, uint64_t hash, bool evictable) override {
        if (evictable) free_[block_id] = hash;
        else free_.erase(block_id);
    }
    int evict(long now) override {
        int best = -1, best_depth = -1;
        long best_next = -1;
        for (auto [id, h] : free_) {
            long next = std::numeric_limits<long>::max();
            int depth = 0;
            auto it = uses_.find(h);
            if (it != uses_.end()) {
                auto p = std::upper_bound(it->second.begin(), it->second.end(), now);
                if (p != it->second.end()) next = *p;
                depth = depth_[h];
            }
            bool better = next > best_next ||
                          (next == best_next && (depth > best_depth || (depth == best_depth && id < best)));
            if (better) best = id, best_next = next, best_depth = depth;
        }
        if (best != -1) free_.erase(best);
        return best;
    }
    std::string name() const override { return "belady"; }

private:
    std::unordered_map<uint64_t, std::vector<long>> uses_;  // hash -> event indices of A events looking it up
    std::unordered_map<uint64_t, int> depth_;               // hash -> position in its chain
    std::unordered_map<int, uint64_t> free_;                // evictable block -> its hash
};
