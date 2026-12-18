// Interaction first: when playback saturates the GPU, the window and the menu must not suffer for it. During
// a resize or a switch to full screen (the size changed less than kResizeYieldUs ago), and with the menu open
// while playback was missing frames when it opened, interpolation is suspended: SPAN and the sound continue,
// the image stays correct, and the freed GPU serves the interface. It resumes at the end of the resize or
// when the menu closes (the same path as the hidden window). Pure.
#pragma once

#include <cstdint>

namespace kirari::app::play {

inline constexpr std::int64_t kResizeYieldUs = 500'000;       // after the last size change
inline constexpr std::int64_t kStruggleRecentUs = 2'000'000;  // a frame missed since: playback is struggling

class InteractionYield {
 public:
  // One round: the window's size, the menu, and the total of missed frames (FrameStats::missing). Returns
  // true when interpolation must be suspended.
  bool tick(std::int64_t now_us, int width, int height, bool menu_open, std::int64_t missing) {
    if (missing > missing_) missed_at_ = now_us;
    missing_ = missing;
    if (width != width_ || height != height_) {
      if (width_ != 0 || height_ != 0) resized_at_ = now_us;
      width_ = width;
      height_ = height;
    }
    const bool struggling = missed_at_ != 0 && now_us - missed_at_ < kStruggleRecentUs;
    if (menu_open && !menu_open_) menu_latched_ = struggling;  // decided at opening, held until closing
    if (!menu_open) menu_latched_ = false;
    menu_open_ = menu_open;
    const bool resizing = resized_at_ != 0 && now_us - resized_at_ < kResizeYieldUs;
    return resizing || menu_latched_;
  }

 private:
  int width_ = 0;
  int height_ = 0;
  std::int64_t resized_at_ = 0;
  std::int64_t missing_ = 0;
  std::int64_t missed_at_ = 0;
  bool menu_open_ = false;
  bool menu_latched_ = false;
};

}  // namespace kirari::app::play
