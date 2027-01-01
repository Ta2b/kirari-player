// Interaction first: when playback saturates the GPU, the window and the menu must not suffer for it. During
// a resize or a switch to full screen (the size changed less than kResizeYieldUs ago), and with the menu open
// while playback was missing frames when it opened, interpolation is suspended: SPAN and the sound continue,
// the image stays correct, and the freed GPU serves the interface. It resumes at the end of the resize or
// when the menu closes (the same path as the hidden window). Pure.
#pragma once

#include <cstdint>

namespace kirari::app::play {

inline constexpr std::int64_t kResizeYieldUs = 500'000;      // after the last size change
inline constexpr std::int64_t kStruggleWindowUs = 1'000'000;  // sliding window for sustained frame misses
inline constexpr std::int64_t kStruggleMisses = 3;            // missed frames within window to trigger yield

class InteractionYield {
 public:
  // One round: the window's size, the menu, and the total of missed frames (FrameStats::missing). Returns
  // true when interpolation must be suspended.
  bool tick(std::int64_t now_us, int width, int height, bool menu_open, std::int64_t missing) {
    if (window_start_us_ == 0 || now_us - window_start_us_ >= kStruggleWindowUs) {
      window_start_us_ = now_us;
      window_misses_ = 0;
    }
    if (missing > missing_) {
      window_misses_ += missing - missing_;
      if (window_misses_ >= kStruggleMisses) struggled_at_ = now_us;
    }
    missing_ = missing;
    if (width != width_ || height != height_) {
      if (width_ != 0 || height_ != 0) resized_at_ = now_us;
      width_ = width;
      height_ = height;
    }
    const bool struggling = struggled_at_ != 0 && now_us - struggled_at_ < kStruggleWindowUs;
    const bool menu_yield = menu_open && struggling;
    const bool resizing = resized_at_ != 0 && now_us - resized_at_ < kResizeYieldUs;
    return resizing || menu_yield;
  }

 private:
  int width_ = 0;
  int height_ = 0;
  std::int64_t resized_at_ = 0;
  std::int64_t missing_ = 0;
  std::int64_t window_start_us_ = 0;
  std::int64_t window_misses_ = 0;
  std::int64_t struggled_at_ = 0;
};

}  // namespace kirari::app::play
