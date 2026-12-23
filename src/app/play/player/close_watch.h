// A guard on a wait without a timeout. pl_gpu_finish and the destruction of Vulkan objects wait for the GPU
// without limit: on a stuck GPU (looping kernel, frozen driver), the already hidden window would leave a
// process that never ends. As long as the guard lives, a thread waits `limit`; past that delay it calls
// `on_stuck` (to the log, then exiting the process). Destroyed in time, it does nothing.
#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>
#include <utility>

#include "core/thread.h"

namespace kirari::app::play {

class CloseWatch {
 public:
  CloseWatch(std::chrono::milliseconds limit, std::function<void()> on_stuck) {
    // start_thread never throws (without a thread: no guard, closing waits without limit) and an exception
    // from the action (spdlog can throw) becomes a lost refusal, not a terminate.
    auto started = start_thread(
        "close guard", ThreadReport([](const Refusal&) {}),
        [this, limit, action = std::move(on_stuck)](const std::stop_token& stop, const ThreadReport&) {
          std::unique_lock lock(mutex_);
          // False: the delay passed, or, with libstdc++, a stop that came between its check of the condition
          // and its check of the token.
          const bool stopped = wake_.wait_for(lock, stop, limit, [&] { return stop.stop_requested(); });
          if (!stopped && !stop.stop_requested()) action();
        });
    if (started) thread_ = std::move(*started);
  }
  ~CloseWatch() = default;  // std::jthread requests the stop and waits for the thread
  CloseWatch(const CloseWatch&) = delete;
  CloseWatch& operator=(const CloseWatch&) = delete;

 private:
  std::mutex mutex_;
  std::condition_variable_any wake_;
  std::jthread thread_;  // last: it stops before the lock disappears
};

// The guard of a scope left in several places, whose objects join a thread when they are destroyed. Declared
// after them, it arms `guard`, declared before them, as the scope is left.
class CloseWatchOnExit {
 public:
  CloseWatchOnExit(std::optional<CloseWatch>& guard, std::chrono::milliseconds limit,
                   std::function<void()> on_stuck)
      : guard_(guard), limit_(limit), on_stuck_(std::move(on_stuck)) {}
  ~CloseWatchOnExit() { guard_.emplace(limit_, std::move(on_stuck_)); }
  CloseWatchOnExit(const CloseWatchOnExit&) = delete;
  CloseWatchOnExit& operator=(const CloseWatchOnExit&) = delete;

 private:
  std::optional<CloseWatch>& guard_;
  std::chrono::milliseconds limit_;
  std::function<void()> on_stuck_;
};

}  // namespace kirari::app::play
