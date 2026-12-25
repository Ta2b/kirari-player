// The time of a video really played, without its pauses and its seeks: the position alone says where the
// playback is, not how it got there. The automatic theme skip counts its delay in it (skip_offer.h), the
// anime lists do not count an episode one only clicked into (list_sync.h).
#pragma once

#include <cstdint>

#include "core/frame.h"

namespace kirari::app::play {

// The total over one video or one theme, told the position at each round.
class PlayedTime {
 public:
  // The position is the shown image's, which may hold for many rounds (a still shot whose repeated images
  // were dropped, a slow machine): the step to the next one is measured from the round this one arrived, or
  // from the end of the pause.
  void follow(std::int64_t now_us, std::int64_t position_us, bool paused);
  // A round whose playback does not count: the next one is measured from it.
  void pass(std::int64_t now_us, std::int64_t position_us);
  std::int64_t total_us() const { return total_us_; }

 private:
  std::int64_t last_now_us_ = 0;
  std::int64_t last_position_us_ = kNoPts;
  std::int64_t total_us_ = 0;
};

}  // namespace kirari::app::play
