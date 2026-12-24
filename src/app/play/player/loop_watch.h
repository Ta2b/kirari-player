// The window's thread seen from another one: when none of its loops turns for kLoopFrozenAfter (a lock, a
// driver, a disk), the log says so with the current step, and a minidump is written under Windows. The user
// closes a window that does not answer from the system, and nothing else would be left of the cause. A
// swapchain call that freezes has its own guard, which also ends it (present_watch.h).
#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <stop_token>
#include <thread>

namespace kirari::app::play {

// Longer than what a loop does in one round (a window rebuilt, a card reset by the system).
inline constexpr std::chrono::milliseconds kLoopFrozenAfter{8000};
inline constexpr std::chrono::milliseconds kLoopWatchTick{500};

// A round of a loop of the window's thread: a frame shown, the window pumped during a wait, the playback
// loop.
void loop_turned();

// The window's thread waits for what is not a freeze: the user's answer to a system box, a swapchain call
// that may last as long as the window is hidden. Nothing is counted meanwhile, and the count starts over
// after it.
class LoopPause {
 public:
  LoopPause();
  ~LoopPause();
  LoopPause(const LoopPause&) = delete;
  LoopPause& operator=(const LoopPause&) = delete;
};

class LoopWatch {
 public:
  // On the watch's thread, once per freeze: its duration when it is seen, then when it ends.
  struct Events {
    std::function<void(std::chrono::milliseconds)> frozen;
    std::function<void(std::chrono::milliseconds)> over;
  };
  LoopWatch();
  explicit LoopWatch(Events events, std::chrono::milliseconds limit = kLoopFrozenAfter,
                     std::chrono::milliseconds tick = kLoopWatchTick);
  ~LoopWatch();
  LoopWatch(const LoopWatch&) = delete;
  LoopWatch& operator=(const LoopWatch&) = delete;

 private:
  void run(const std::stop_token& stop);

  Events events_;
  std::chrono::milliseconds limit_;
  std::chrono::milliseconds tick_;
  std::thread::id window_thread_;
  std::mutex mutex_;
  std::condition_variable_any wake_;
  std::jthread thread_;  // last: stopped and awaited before the rest
};

}  // namespace kirari::app::play
