// Reader for the event trace written by cachebench/trace.py (format documented there).
#pragma once
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Event {
    char op = 0;            // 'Q' enqueue, 'A' allocate, 'P' append, 'H' hash, 'R' release
    long step = 0;          // schedule() call count, informational
    int seq = 0;
    int nblocks = 0;        // A: blocks the sequence takes
    int real_cached = 0;    // A: blocks the real block manager reused
    int start = 0;          // H: index of the first block that got content
    std::vector<uint64_t> hashes;  // Q/A: lookup chain, H: new contents
};

struct Trace {
    int capacity = 0;
    int block_size = 0;
    std::vector<Event> events;
};

inline Trace read_trace(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    Trace t;
    std::string line, word;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        if (line[0] == '#') {
            ss >> word >> word >> t.capacity >> word >> t.block_size;
            continue;
        }
        Event e;
        int k = 0;
        ss >> e.op >> e.step >> e.seq;
        if (e.op == 'A') ss >> e.nblocks >> e.real_cached >> k;
        else if (e.op == 'H') ss >> e.start >> k;
        else if (e.op == 'Q') ss >> k;
        e.hashes.resize(k);
        for (auto& h : e.hashes) ss >> h;
        if (!ss) throw std::runtime_error("bad trace line: " + line);
        t.events.push_back(std::move(e));
    }
    if (t.capacity <= 0) throw std::runtime_error("missing '# capacity' header in " + path);
    return t;
}
