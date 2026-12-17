// The latency of an output frame: from its submission by gpu (RingFrame::submitted_us) to the instant main
// sees it written. main measures it at each round; gpu reads it at each pair to know which instants will be
// past when they are ready. Under overload, this latency far exceeds an output period: estimating it at one
// period would let frames already late be computed, which main would drop, and the overloaded GPU would fall
// further behind.
//
// Median of the last kSamples measurements: an isolated hitch (first run of an engine, memory taken back by
// the system) does not move it, a lasting load moves it within a few frames. A single writer (main), readers
// on other threads.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "core/clock.h"

namespace kirari::app::play {

class FrameLatency {
 public:
  static constexpr std::size_t kSamples = 9;
  // Beyond it, the measurement says nothing about the GPU (pause, hidden window, main stopped): ignored.
  static constexpr std::int64_t kMaxSampleUs = 1'000'000;

  // main only.
  void observe(std::int64_t latency_us) {
    if (latency_us < 0 || latency_us > kMaxSampleUs) return;
    samples_[next_] = latency_us;
    next_ = (next_ + 1) % kSamples;
    count_ = std::min(count_ + 1, kSamples);
    std::array<std::int64_t, kSamples> sorted = samples_;
    const auto end = sorted.begin() + static_cast<std::ptrdiff_t>(count_);
    const auto middle = sorted.begin() + static_cast<std::ptrdiff_t>(count_ / 2);
    std::nth_element(sorted.begin(), middle, end);
    median_.store(*middle, std::memory_order_relaxed);
  }

  // 0 : aucune mesure encore.
  std::int64_t us() const { return median_.load(std::memory_order_relaxed); }

 private:
  std::array<std::int64_t, kSamples> samples_{};
  std::size_t count_ = 0;
  std::size_t next_ = 0;
  std::atomic<std::int64_t> median_{0};
};

// The media instant when a frame submitted at host_us will be ready: at the earliest one output period later,
// at the latest after the measured frame latency. A frame whose pts comes before it would appear late: main
// would drop it.
inline std::int64_t ready_media_us(const ClockSnapshot& now, std::int64_t host_us, std::int64_t period_us,
                                   std::int64_t latency_us) {
  return std::max(now.media_at(host_us) + period_us, now.media_at(host_us + latency_us));
}

}  // namespace kirari::app::play
