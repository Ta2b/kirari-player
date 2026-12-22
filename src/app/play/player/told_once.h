// What the viewer of a video was already told (Session::take_notice): a cause that lasts comes back at each
// attempt to reopen the audio output and at each reopening of the chain.
#pragma once

#include <algorithm>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "core/types.h"

namespace kirari::app::play {

class ToldOnce {
 public:
  // True: to tell. A missing sound is told once per cause; the others answer a gesture (a seek, a subtitle
  // file dropped on the window) and are told each time.
  bool first(const Refusal& refusal) {
    if (refusal.code != RefusalCode::AudioDeviceUnavailable &&
        refusal.code != RefusalCode::AudioCodecUnavailable && refusal.code != RefusalCode::AudioDecodeFailed)
      return true;
    std::string cause = std::format("{} {}", name(refusal.code), refusal.detail);
    if (std::ranges::contains(told_, cause)) return false;
    told_.push_back(std::move(cause));
    return true;
  }

 private:
  std::vector<std::string> told_;
};

}  // namespace kirari::app::play
