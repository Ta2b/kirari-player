// A guard on a wait without a timeout. pl_gpu_finish and the destruction of Vulkan objects wait for the GPU
// without limit: on a stuck GPU (looping kernel, frozen driver), the already hidden window would leave a
// process that never ends. As long as the guard lives, a thread waits `limit`; past that delay it calls
// `on_stuck` (to the log, then exiting the process). Destroyed in time, it does nothing.
#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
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
        "garde de fermeture", ThreadReport([](const Refusal&) {}),
        [this, limit, action = std::move(on_stuck)](const std::stop_token& stop, const ThreadReport&) {
          std::unique_lock lock(mutex_);
          // False: the delay passed without a stop request.
          if (!wake_.wait_for(lock, stop, limit, [&] { return stop.stop_requested(); })) action();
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

}  // namespace kirari::app::play
