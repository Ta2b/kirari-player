// The "Skip opening" button during a theme (credits_skip_target), like Netflix: it appears alone for kOfferUs
// at the start of the theme, then comes back with the bar. With automatic skipping (PlaySettings::auto_skip),
// it fills up during the chosen delay, counted in playback time (a pause, a seek or the open menu stop it),
// then the theme is skipped; when the theme ends the video, the next episode card counts that delay in the
// button's place. Escape cancels that skip, "Watch credits" on the card too. A theme already skipped on its
// own is not skipped a second time if one goes back into it: one wanted to see it.
#pragma once

#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include "app/play/session/input.h"
#include "app/play/ui/controls.h"

namespace kirari::app::play {

struct SkipChoice {
  bool button = true;      // PlaySettings::skip_button
  bool automatic = false;  // PlaySettings::auto_skip
  int delay_s = 3;         // PlaySettings::auto_skip_delay_s
  // The next episode card holds the end (next_card_due), shown or closed by "Watch credits": the button is
  // not drawn there, so Enter does not act on it.
  bool next_card = false;
  bool card_closed = false;  // by "Watch credits"
  // The settings menu is open: the button is hidden under it, the countdown waits.
  bool menu_open = false;
};

class SkipOffer {
 public:
  static constexpr std::int64_t kOfferUs = 8'000'000;
  static constexpr std::int64_t kFadeUs = 300'000;

  // One frame: follows the theme we are in, pushes SkipCredits when the delay has elapsed. bar_shown: the bar
  // is visible. True when the button requests a frame (it is animating, bar hidden).
  bool follow(std::int64_t now_us, const ControlsView& view, const SkipChoice& choice, bool bar_shown,
              std::vector<Input>& actions);
  // Escape: cancels the automatic skip in progress; true if there was one.
  bool cancel();
  // Another video: its themes have not been skipped yet.
  void forget();

  bool visible() const { return visible_; }  // on screen: Enter presses it
  float offer() const {
    return offer_;
  }  // 1 alone at the start of the theme, then fades out; 0
     // otherwise
  float countdown() const {
    return countdown_;
  }  // from 0 to 1 during the delay; negative without automatic
     // skipping
  // The playback left before the automatic skip, for the card; nothing without a countdown.
  std::optional<std::int64_t> skips_in_us() const {
    return countdown_ < 0.0F ? std::nullopt : std::optional(left_us_);
  }

 private:
  // The countdown of the automatic skip, and the skip at its end.
  void count(const SkipChoice& choice, std::vector<Input>& actions);

  std::optional<std::int64_t> key_;    // the start of the offered theme
  std::int64_t since_us_ = 0;          // interface clock when it arrived
  std::int64_t last_position_us_ = 0;  // playback position at the previous frame
  std::int64_t last_now_us_ = 0;
  std::int64_t played_us_ = 0;  // playback time in the theme, without the seeks
  std::int64_t left_us_ = 0;    // of the delay, during a countdown
  std::int64_t drawn_us_ = 0;
  float drawn_offer_ = 0.0F;
  bool card_ = false;
  float drawn_countdown_ = -1.0F;
  bool cancelled_ = false;
  std::set<std::int64_t> skipped_;  // the themes already skipped on their own in this video
  bool visible_ = false;
  float offer_ = 0.0F;
  float countdown_ = -1.0F;
};

}  // namespace kirari::app::play
