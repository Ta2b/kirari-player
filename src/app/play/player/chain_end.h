// The decisions taken when an opening of the chain ends (player_run.cpp) and when playback moves to another
// engine (player.cpp), apart from the window and the threads they act on.
#pragma once

#include <cstdint>
#include <optional>
#include <variant>

#include "app/play/session/input.h"
#include "core/engines.h"

namespace kirari::app::play {

// What follows the end of an opening of the chain, known before its teardown, which takes seconds.
enum class AfterChain : std::uint8_t {
  Reopens,  // this video again, or the next one: "Loading" replaces the frame that no longer responds
  Home,     // the video is over, the home screen comes back: "Loading" too
  Leaves,   // the player closes: the window hides, the files of other launches are no longer taken
  Fails,    // play() says the failure, or relaunches: the window stays as it is
};

// quit: the user asked for it; back_home: the end of a video brings back to the home screen (Player).
constexpr AfterChain after_chain(bool reopens, bool quit, bool failed, bool back_home) {
  if (reopens) return AfterChain::Reopens;
  if (quit) return AfterChain::Leaves;
  if (failed) return AfterChain::Fails;
  // Opened on a file, the player closes at its end as if q had been pressed.
  return back_home ? AfterChain::Home : AfterChain::Leaves;
}

// The engine chosen during playback plays now: a preset's chain, built for the other one (its tier, its
// models), is built again. The wizard does not come here, its video is opened from the start.
inline bool rebuilds_preset(const EngineChange& request, std::optional<core::EngineId> before,
                            std::optional<core::EngineId> now) {
  return std::holds_alternative<UseEngine>(request) && before != now;
}

}  // namespace kirari::app::play
