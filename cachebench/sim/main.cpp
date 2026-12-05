// Replay block traces under several eviction policies and print a CSV row per (trace, policy).
//   ./sim ../traces/*.trace
// Row "lru" is the exact nano-vllm replica: its mismatches column must be 0.
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cache.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s TRACE...\n", argv[0]);
        return 2;
    }
    std::printf("trace,capacity,policy,eligible,hits,hit_rate,content_evictions,overflow,peak_overflow,mismatches,first_mismatch\n");
    int bad = 0;
    for (int a = 1; a < argc; ++a) {
        std::string path = argv[a];
        try {
            Trace t = read_trace(path);
            using Make = std::function<std::unique_ptr<EvictionPolicy>()>;
            std::vector<std::pair<std::string, std::pair<Make, bool>>> runs = {
                {"lru",           {[] { return std::make_unique<LRU>(); }, false}},
                {"lru+blank",     {[] { return std::make_unique<LRU>(); }, true}},
                {"mru+blank",     {[] { return std::make_unique<MRU>(); }, true}},
                {"belady+blank",  {[&t] { return std::make_unique<Belady>(t); }, true}},
            };
            std::string name = path.substr(path.find_last_of('/') + 1);
            for (auto& [label, spec] : runs) {
                SimCache cache(t.capacity, spec.first(), spec.second);
                for (long i = 0; i < (long)t.events.size(); ++i) cache.apply(t.events[i], i);
                const SimStats& s = cache.stats();
                std::printf("%s,%d,%s,%ld,%ld,%.4f,%ld,%ld,%ld,%ld,%ld\n", name.c_str(), t.capacity, label.c_str(),
                            s.eligible, s.hits, s.eligible ? (double)s.hits / s.eligible : 0.0,
                            s.content_evictions, s.overflow, s.peak_overflow, label == "lru" ? s.mismatches : -1,
                            label == "lru" ? s.first_mismatch : -1);
                if (label == "lru" && s.mismatches) ++bad;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "%s: %s\n", path.c_str(), ex.what());
            ++bad;
        }
    }
    return bad ? 1 : 0;
}
