// How late the machine is while a test runs: a thread that naps over and over, and adds up what the scheduler
// makes it wait beyond each nap. A test of real time adds it to its bound, which stays the same on a machine
// at rest and no longer blames the code for the load of a shared runner.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <stop_token>
#include <thread>

namespace kirari::test {

class MachineLag {
 public:
  MachineLag() : watcher_([this](const std::stop_token& stop) { watch(stop); }) {}

  // The time lost since the creation, the nap under way included: it is late too when the machine is.
  std::chrono::microseconds total() const {
    return std::chrono::microseconds(lost_us_.load() + late_us(nap_from_us_.load()));
  }

 private:
  static constexpr std::int64_t kNapUs = 2'000;
  // What the system's timers add to a nap on a machine at rest, not counted: Windows wakes a thread on its
  // 15.6 ms tick.
#ifdef _WIN32
  static constexpr std::int64_t kAtRestUs = 16'000;
#else
  static constexpr std::int64_t kAtRestUs = 2'000;
#endif

  static std::int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  static std::int64_t late_us(std::int64_t nap_from_us) {
    const std::int64_t late = now_us() - nap_from_us - kNapUs;
    return late > kAtRestUs ? late : 0;
  }
  void watch(const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      std::this_thread::sleep_for(std::chrono::microseconds(kNapUs));
      lost_us_ += late_us(nap_from_us_.load());
      nap_from_us_ = now_us();
    }
  }

  std::atomic<std::int64_t> lost_us_{0};
  std::atomic<std::int64_t> nap_from_us_{now_us()};
  std::jthread watcher_;
};

}  // namespace kirari::test
