// The "Skip opening" button and automatic skipping (skip_offer.h).
#include "app/play/ui/skip_offer.h"

#include <algorithm>

#include "app/play/session/chapters.h"

namespace kirari::app::play {

bool SkipOffer::follow(std::int64_t now_us, const ControlsView& view, const SkipChoice& choice,
                       bool bar_shown, std::vector<Input>& actions) {
  std::optional<std::int64_t> key;
  if (credits_skip_target(view.chapters, view.position_us, view.duration_us))
    if (const auto here = chapter_at(view.chapters, view.position_us)) key = view.chapters[*here].start_us;
  const bool arrived = key != key_;
  if (arrived) {
    key_ = key;
    since_us_ = now_us;
    from_us_ = view.position_us;
    cancelled_ = false;
  }
  if (choice.next_card) {
    cancelled_ = true;  // the card leaving does not bring a countdown back on this theme
    visible_ = false;
    offer_ = 0.0F;
    countdown_ = -1.0F;
    return false;
  }
  const std::int64_t age = now_us - since_us_;
  offer_ = !key_ || age >= kOfferUs + kFadeUs
               ? 0.0F
               : std::clamp(static_cast<float>(kOfferUs + kFadeUs - age) / static_cast<float>(kFadeUs), 0.0F,
                            1.0F);
  countdown_ = -1.0F;
  if (key_ && choice.automatic && !cancelled_ && !skipped_.contains(*key_)) {
    const std::int64_t delay_us = std::int64_t{std::max(choice.delay_s, 0)} * 1'000'000;
    const std::int64_t played = std::max<std::int64_t>(view.position_us - from_us_, 0);
    if (played >= delay_us) {
      skipped_.insert(*key_);
      actions.emplace_back(SkipCredits{});
    } else {
      countdown_ = static_cast<float>(played) / static_cast<float>(delay_us);
    }
  }
  visible_ = key_ && (countdown_ >= 0.0F || (choice.button && (offer_ > 0.0F || bar_shown)));
  // Bar hidden, Controls recomposes nothing: the button requests its frames itself, at ~60 Hz.
  const bool animated = offer_ > 0.0F || countdown_ >= 0.0F;
  if (arrived && key_) return true;
  if (!animated || now_us - drawn_us_ < kUiFrameUs) return false;
  drawn_us_ = now_us;
  return true;
}

bool SkipOffer::cancel() {
  if (countdown_ < 0.0F) return false;
  cancelled_ = true;
  countdown_ = -1.0F;
  return true;
}

void SkipOffer::forget() {
  skipped_.clear();
  key_.reset();
}

}  // namespace kirari::app::play
