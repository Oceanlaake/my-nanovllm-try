// Block-level model of nanovllm's BlockManager, with the eviction choice delegated to a policy.
#pragma once
#include <cstdint>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "policy.h"

struct SimStats {
    long eligible = 0;          // full blocks looked up at allocate (last block excluded)
    long hits = 0;              // of those, reused
    long content_evictions = 0; // overwritten blocks that still held a findable content
    long mismatches = 0;        // allocates whose hit count differs from the real run
    long first_mismatch = -1;   // event index of the first one
    long overflow = 0;          // blocks borrowed beyond capacity (see take_block)
    long peak_overflow = 0;
};

class SimCache {
public:
    // blank_first=false routes every free block through the policy (exact nano-vllm replica with LRU).
    // blank_first=true keeps content-less blocks in a separate pool that is always used up first,
    // so the policy only ever chooses among blocks that still hold reusable content.
    SimCache(int capacity, std::unique_ptr<EvictionPolicy> policy, bool blank_first)
        : blocks_(capacity), policy_(std::move(policy)), blank_first_(blank_first) {
        for (int i = 0; i < capacity; ++i) {
            if (blank_first_) blank_.push_back(i);
            else policy_->set_evictable(i, 0, true);
        }
    }

    void apply(const Event& e, long now) {
        switch (e.op) {
        case 'A': {
            int cached = allocate(e.seq, e.nblocks, e.hashes, now);
            if (cached != e.real_cached) {
                if (stats_.mismatches++ == 0) stats_.first_mismatch = now;
            }
            break;
        }
        case 'P': seq_blocks_[e.seq].push_back(take_block(now)); break;
        case 'H': set_contents(e.seq, e.start, e.hashes); break;
        case 'R': release(e.seq); break;
        case 'Q': break;  // queue knowledge: not used by the current policies
        default: throw std::runtime_error(std::string("unknown op ") + e.op);
        }
    }

    const SimStats& stats() const { return stats_; }
    const EvictionPolicy& policy() const { return *policy_; }

private:
    struct Block {
        uint64_t hash = 0;
        bool has_hash = false;
        int ref = 0;
        bool extra = false;  // borrowed beyond capacity
    };

    bool findable(int id) const {
        if (!blocks_[id].has_hash) return false;
        auto it = hash_to_block_.find(blocks_[id].hash);
        return it != hash_to_block_.end() && it->second == id;
    }

    // Lookup stops at the first miss: chained hashes make later blocks unusable without it.
    int allocate(int seq, int nblocks, const std::vector<uint64_t>& lookup, long now) {
        auto& table = seq_blocks_[seq];
        if (!table.empty()) throw std::runtime_error("allocate on a sequence that holds blocks");
        int cached = 0;
        for (uint64_t h : lookup) {
            auto it = hash_to_block_.find(h);
            if (it == hash_to_block_.end()) break;
            int id = it->second;
            if (blocks_[id].ref++ == 0) policy_->set_evictable(id, h, false);
            table.push_back(id);
            ++cached;
        }
        for (int i = cached; i < nblocks; ++i) table.push_back(take_block(now));
        stats_.eligible += (long)lookup.size();
        stats_.hits += cached;
        return cached;
    }

    int take_block(long now) {
        int id;
        if (blank_first_ && !blank_.empty()) {
            id = blank_.front();
            blank_.pop_front();
        } else {
            id = policy_->evict(now);
            if (id < 0) {
                // The trace's schedule was admitted against the REAL cache. Another policy can need a
                // few more blocks at a time (e.g. a same-step neighbour no longer shares a hit block),
                // which the real scheduler would have deferred. Borrow a temporary block instead of
                // re-scheduling; it is retired when freed, and the amount is reported.
                id = (int)blocks_.size();
                blocks_.push_back(Block{});
                blocks_.back().extra = true;
                ++stats_.overflow;
                if (++live_extra_ > stats_.peak_overflow) stats_.peak_overflow = live_extra_;
            }
        }
        Block& b = blocks_[id];
        if (findable(id)) {
            hash_to_block_.erase(b.hash);
            ++stats_.content_evictions;
        }
        b.hash = 0;
        b.has_hash = false;
        b.ref = 1;
        return id;
    }

    void set_contents(int seq, int start, const std::vector<uint64_t>& hs) {
        auto& table = seq_blocks_.at(seq);
        for (size_t j = 0; j < hs.size(); ++j) {
            int id = table.at(start + j);
            blocks_[id].hash = hs[j];
            blocks_[id].has_hash = true;
            hash_to_block_[hs[j]] = id;  // a later duplicate wins, as in nanovllm
        }
    }

    void release(int seq) {
        auto it = seq_blocks_.find(seq);
        if (it == seq_blocks_.end()) return;
        auto& table = it->second;
        for (auto r = table.rbegin(); r != table.rend(); ++r) {  // same order as nanovllm
            int id = *r;
            if (--blocks_[id].ref > 0) continue;
            if (blocks_[id].extra) {  // retire borrowed block
                if (findable(id)) hash_to_block_.erase(blocks_[id].hash);
                blocks_[id].has_hash = false;
                --live_extra_;
                continue;
            }
            if (blank_first_ && !findable(id)) blank_.push_back(id);
            else policy_->set_evictable(id, blocks_[id].hash, true);
        }
        seq_blocks_.erase(it);
    }

    std::vector<Block> blocks_;
    std::unordered_map<uint64_t, int> hash_to_block_;      // only contents still findable
    std::unordered_map<int, std::vector<int>> seq_blocks_; // seq -> its block table
    std::deque<int> blank_;
    std::unique_ptr<EvictionPolicy> policy_;
    bool blank_first_;
    SimStats stats_;
    long live_extra_ = 0;
};
