// Log of destroyed buffers and images. A Vulkan handle value is reused after destruction, for another object:
// a recording cache whose key carries handles reads there those it must forget before any lookup, otherwise
// it would replay descriptors to memory already given back. Any thread can write; reading only takes the lock
// if a destruction has happened since the previous one.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <vector>

namespace kirari::gpu::vk {

// A non-dispatchable handle as an integer: a pointer on 64 bits, a 64-bit integer elsewhere.
template <class Handle>
std::uint64_t handle_word(Handle handle) {
  if constexpr (std::is_pointer_v<Handle>) {
    return reinterpret_cast<std::uintptr_t>(handle);
  } else {
    return static_cast<std::uint64_t>(handle);
  }
}

class DestroyedLog {
 public:
  static constexpr std::size_t kCapacity = 1024;

  struct Read {
    std::uint64_t mark = 0;  // to keep for the next read
    bool complete = true;    // false: destructions are lost, everything must be forgotten
  };

  void note(std::uint64_t handle) {
    const std::scoped_lock lock(mutex_);
    const std::uint64_t at = count_.load(std::memory_order_relaxed);
    ring_[at % kCapacity] = handle;
    count_.store(at + 1, std::memory_order_release);
  }

  // The number of the next destruction.
  std::uint64_t mark() const { return count_.load(std::memory_order_acquire); }

  // Adds to out the handles destroyed since the mark from.
  Read since(std::uint64_t from, std::vector<std::uint64_t>& out) const {
    const std::scoped_lock lock(mutex_);
    const std::uint64_t end = count_.load(std::memory_order_relaxed);
    if (end - from > kCapacity) return {.mark = end, .complete = false};
    for (std::uint64_t i = from; i < end; ++i) out.push_back(ring_[i % kCapacity]);
    return {.mark = end, .complete = true};
  }

 private:
  mutable std::mutex mutex_;
  std::array<std::uint64_t, kCapacity> ring_{};
  std::atomic<std::uint64_t> count_{0};
};

// The reading of the log by a cache: each advance() reads the destructions that happened since the previous
// one.
class DestroyedWatch {
 public:
  explicit DestroyedWatch(const DestroyedLog& log) : log_(&log), mark_(log.mark()) {}

  // True if a buffer or an image has been destroyed since the previous call. gone() only answers about what
  // this call read: a handle destroyed before, and maybe already reused, is no longer there.
  bool advance() {
    gone_.clear();
    complete_ = true;
    if (log_->mark() == mark_) return false;
    const DestroyedLog::Read read = log_->since(mark_, gone_);
    mark_ = read.mark;
    complete_ = read.complete;
    return true;
  }

  // The handle is among those the last advance() read, or the log has lost some: everything must be
  // forgotten.
  template <class Handle>
  bool gone(Handle handle) const {
    return !complete_ || std::ranges::contains(gone_, handle_word(handle));
  }

 private:
  const DestroyedLog* log_;
  std::uint64_t mark_;
  bool complete_ = true;
  std::vector<std::uint64_t> gone_;
};

}  // namespace kirari::gpu::vk
