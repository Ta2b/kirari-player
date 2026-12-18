// A periodic sampling that only runs as long as it is read: sampling the video memory and GPU load serves the
// OSD, and would otherwise go on every 500 ms until the end of the episode once the OSD is hidden. The
// sampling thread waits here between two rounds; without a read since idle_after, it sleeps until the next
// one, which wakes it at once.
#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <stop_token>

namespace kirari::app::play {

class SampleDemand {
 public:
  using Clock = std::chrono::steady_clock;

  // A reader has just asked for the value: called from any thread.
  void asked() {
    {
      const std::scoped_lock lock(mutex_);
      last_ = Clock::now();
    }
    wake_.notify_all();
  }

  // Waits for the next round: period, then as long as nobody has read since idle_after. false: stop
  // requested.
  bool wait(const std::stop_token& stop, Clock::duration period, Clock::duration idle_after) {
    std::unique_lock lock(mutex_);
    wake_.wait_for(lock, stop, period, [] { return false; });
    wake_.wait(lock, stop, [&] { return last_ && Clock::now() - *last_ < idle_after; });
    return !stop.stop_requested();
  }

 private:
  std::mutex mutex_;
  std::condition_variable_any wake_;
  std::optional<Clock::time_point> last_;  // nothing: never read
};

}  // namespace kirari::app::play
