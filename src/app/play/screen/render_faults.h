// What libplacebo's renderer leaves out after a failure: a step that fails once (an intermediate texture, the
// overlays, a pass of the grade) is off for every following frame, and pl_render_image still succeeds. Video
// memory full for a moment would thus take the grade or the subtitles away until the player closes: the
// failure is told once, and the step tried again, further and further apart while it keeps failing. Pure.
#pragma once

#include <algorithm>
#include <cstdint>

namespace kirari::app::play {

class RenderFaults {
 public:
  static constexpr std::int64_t kFirstRetryUs = 1'000'000;
  static constexpr std::int64_t kLastRetryUs = 60'000'000;

  struct Action {
    bool tell = false;   // a failure not told yet
    bool retry = false;  // clear the renderer's errors: the next frame tries again
  };
  // errors: the renderer's (pl_render_error bits), after a frame.
  Action seen(std::uint32_t errors, std::int64_t now_us) {
    if (errors == 0) {
      delay_us_ = 0;
      return {};
    }
    if (delay_us_ == 0) {  // the first failure
      delay_us_ = kFirstRetryUs;
      retry_at_us_ = now_us + delay_us_;
    }
    const bool told = (errors & ~told_) == 0;
    told_ |= errors;
    const bool retry = now_us >= retry_at_us_;
    if (retry) {
      delay_us_ = std::min(2 * delay_us_, kLastRetryUs);
      retry_at_us_ = now_us + delay_us_;
    }
    return {.tell = !told, .retry = retry};
  }

 private:
  std::uint32_t told_ = 0;
  std::int64_t delay_us_ = 0;  // 0: no failure under way
  std::int64_t retry_at_us_ = 0;
};

}  // namespace kirari::app::play
