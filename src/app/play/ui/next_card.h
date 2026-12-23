// The "Next episode" card at the end of an episode, like Netflix: at the bottom right, in place of the "Skip"
// button, the next episode's image (next_preview.h), its title, the time before moving on when chained
// playback or the automatic skip of the ending is active, and two buttons: "Play now" (like N) and "Watch
// credits", which closes it for this episode. It appears during the ending, or in the last kNextEpisodeLeadUs
// seconds.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <imgui.h>

#include "app/play/session/input.h"
#include "app/play/ui/controls_draw.h"

namespace kirari::app::play {

inline constexpr std::int64_t kNextEpisodeLeadUs = 20'000'000;

// Is the card due at this position (next episode known, not closed)?
bool next_card_due(const ControlsView& view, const std::string& next_episode);

// When the card moves on, translated: at the automatic skip of the ending (skips_in_us, skip_offer.h) if one
// counts down, or at the end of the video if it comes before. chained: the next episode then starts; without
// it, only the skip is told. Empty when nothing moves on by itself.
std::string next_card_clock(const ControlsView& view, bool chained, std::optional<std::int64_t> skips_in_us);

struct NextCardView {
  std::string title;                 // the next episode
  std::optional<PreviewTile> image;  // nothing: not ready yet, or video without a preview
  std::string clock;                 // next_card_clock
};

struct NextCardResult {
  bool hovered = false;
  bool dismissed = false;  // "Watch credits"
};

// Where and how to place it: right and bottom, its edges in pixels; top, how high it may go, its image left
// out when there is no room for it; alpha during its appearance; inputs false while it disappears (its
// buttons no longer respond).
struct NextCardPlace {
  float right = 0.0F;
  float bottom = 0.0F;
  float top = 0.0F;
  float scale = 1.0F;
  float alpha = 1.0F;
  bool inputs = true;
};
NextCardResult draw_next_card(const NextCardView& card, const NextCardPlace& place,
                              std::vector<Input>& actions);

}  // namespace kirari::app::play
