// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

namespace kvcached {

// Counters for the physical-retirement path. All fields are monotonic unless
// reset through the pybind accessor. Times are host wall-clock nanoseconds
// around the corresponding call; they include driver time.
struct RetireStats {
  std::atomic<uint64_t> prepare_total_ns{0};
  std::atomic<uint64_t> commit_total_ns{0};
  std::atomic<uint64_t> lock_wait_ns{0};
  std::atomic<uint64_t> page_unmap_ops{0};
  std::atomic<uint64_t> page_unmap_ns{0};
  std::atomic<uint64_t> zero_map_ops{0};
  std::atomic<uint64_t> zero_map_ns{0};
  std::atomic<uint64_t> zero_unmap_ops{0};
  std::atomic<uint64_t> zero_unmap_ns{0};
  std::atomic<uint64_t> phys_map_ops{0};
  std::atomic<uint64_t> phys_map_ns{0};
  std::atomic<uint64_t> phys_free_ops{0};
  std::atomic<uint64_t> phys_free_ns{0};
};

inline RetireStats &retire_stats() {
  static RetireStats stats;
  return stats;
}

inline uint64_t now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

// Adds elapsed time to `ns` and, when supplied, increments the op counter.
class ScopedStat {
public:
  ScopedStat(std::atomic<uint64_t> &ns, std::atomic<uint64_t> *ops = nullptr)
      : ns_(ns), ops_(ops), start_(now_ns()) {}
  ScopedStat(const ScopedStat &) = delete;
  ScopedStat &operator=(const ScopedStat &) = delete;
  ~ScopedStat() {
    ns_.fetch_add(now_ns() - start_, std::memory_order_relaxed);
    if (ops_ != nullptr) {
      ops_->fetch_add(1, std::memory_order_relaxed);
    }
  }

private:
  std::atomic<uint64_t> &ns_;
  std::atomic<uint64_t> *ops_;
  uint64_t start_;
};

} // namespace kvcached
