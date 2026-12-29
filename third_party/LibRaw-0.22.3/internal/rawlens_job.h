// RawLens extension for the bundled LibRaw. SPDX-License-Identifier: LGPL-2.1-only
#pragma once
#include <atomic>
namespace rawlens_job {
struct Ticket {
    const std::atomic<int>* generation;
    int expected;
    bool background;
    bool stale() const {
        return generation && generation->load(std::memory_order_relaxed) != expected;
    }
};
// Only the calling worker installs a ticket. Copy it before entering OpenMP.
inline Ticket& current() {
    static thread_local Ticket t = {nullptr, 0, false};
    return t;
}
struct Scope {
    Ticket previous;
    Scope(const std::atomic<int>* gen, int id, bool background=false) : previous(current()) {
        current() = {gen, id, background};
    }
    ~Scope() { current() = previous; }
};
}
