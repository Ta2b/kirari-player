// Exclusive lock per cache key, between threads and between processes.
//
// The lock file is only removed by the cache purge, for an engine that is gone (cache_purge.cpp). Replacing
// its inode could let a third process lock another file while a first one holds the old one: under POSIX,
// acquire checks again after taking it that the lock still bears its path, and otherwise reopens it. The
// kernel releases the lock when the process closes it or dies.
#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <stop_token>

#include "core/types.h"

namespace kirari::onnx {

enum class LockWait : std::uint8_t {
  Block,    // waits, in slices of 20 ms, for the lock, the stop or the maximum delay
  TryOnly,  // returns CacheBusy at once if the lock is held
};

// Beyond this, a Block wait returns CacheBusy: another frozen process does not block forever. Longer than the
// longest build measured, that of a TensorRT engine (about twenty minutes), since removed; not measured again
// for Vulkan builds.
inline constexpr std::chrono::minutes kMaxLockWait{45};

class KeyLock {
 public:
  static std::expected<KeyLock, Refusal> acquire(const std::filesystem::path& lock_file,
                                                 const std::stop_token& stop = {},
                                                 LockWait wait = LockWait::Block,
                                                 std::chrono::milliseconds max_wait = kMaxLockWait);

  KeyLock(KeyLock&& other) noexcept;
  KeyLock& operator=(KeyLock&& other) noexcept;
  KeyLock(const KeyLock&) = delete;
  KeyLock& operator=(const KeyLock&) = delete;
  ~KeyLock();

 private:
  explicit KeyLock(std::intptr_t handle) : handle_(handle) {}
  void close() noexcept;

  std::intptr_t handle_;  // POSIX descriptor, or Windows HANDLE
};

}  // namespace kirari::onnx
