// What a screen of its own (home, assistant, calibration) does with a frame that was not shown: a lost GPU
// ends it, the caller restarts the player; any other error (a surface lost while the system changes the
// display, a submission refused) is logged once, and the next frame tries again.
#pragma once

#include <expected>
#include <string>
#include <utility>

#include "core/log.h"
#include "core/types.h"

namespace kirari::app::play {

class ShowErrors {
 public:
  explicit ShowErrors(std::string screen) : screen_(std::move(screen)) {}

  // shown: what PlaceboScreen::show returned. true: the screen cannot go on.
  template <class T>
  bool ends(const std::expected<T, Refusal>& shown) {
    if (shown) {
      failed_ = false;
      return false;
    }
    if (shown.error().code == RefusalCode::DeviceLost) return true;
    if (!std::exchange(failed_, true)) log_channel("app")->warn("{}: {}", screen_, shown.error().detail);
    return false;
  }

 private:
  std::string screen_;  // in the log
  bool failed_ = false;
};

}  // namespace kirari::app::play
