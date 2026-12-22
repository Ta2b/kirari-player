// The "Skip opening" button and automatic skipping (skip_offer.h).
#include "app/play/ui/skip_offer.h"

#include <algorithm>
#include <utility>

#include "app/play/session/chapters.h"

namespace kirari::app::play {
namespace {

constexpr std::int64_t kPlaybackSlackUs = 250'000;

}  // namespace

bool SkipOffer::follow(std::int64_t now_us, const ControlsView& view, const SkipChoice& choice,
                       bool bar_shown, std::vector<Input>& actions) {
  std::optional<std::int64_t> key;
  if (credits_skip_target(view.chapters, view.position_us, view.duration_us))
    if (const auto here = chapter_at(view.chapters, view.position_us)) key = view.chapters[*here].start_us;
  const bool arrived = key != key_;
  if (arrived) {
    key_ = key;
    since_us_ = now_us;
    played_us_ = 0;
    cancelled_ = false;
  } else {
    // A step forward no longer than the time elapsed (with a frame of margin) is playback; a jump (an arrow
    // key, a click on the bar) or a step back is a seek and does not bring the skip closer.
    const std::int64_t step = view.position_us - last_position_us_;
    if (step > 0 && step <= now_us - last_now_us_ + kPlaybackSlackUs && !choice.menu_open) played_us_ += step;
  }
  last_position_us_ = view.position_us;
  last_now_us_ = now_us;
  // The card arriving on a hidden bar asks for the frame that draws it.
  const bool card_changed = std::exchange(card_, choice.next_card) != choice.next_card;
  if (choice.next_card) {
    cancelled_ = true;  // the card leaving does not bring a countdown back on this theme
    visible_ = false;
    offer_ = 0.0F;
    countdown_ = -1.0F;
    return card_changed;
  }
  const std::int64_t age = now_us - since_us_;
  offer_ = !key_ || age >= kOfferUs + kFadeUs
               ? 0.0F
               : std::clamp(static_cast<float>(kOfferUs + kFadeUs - age) / static_cast<float>(kFadeUs), 0.0F,
                            1.0F);
  countdown_ = -1.0F;
  if (key_ && choice.automatic && !cancelled_ && !skipped_.contains(*key_)) {
    const std::int64_t delay_us = std::int64_t{std::max(choice.delay_s, 0)} * 1'000'000;
    const std::int64_t played = played_us_;
    if (played >= delay_us) {
      skipped_.insert(*key_);
      actions.emplace_back(SkipCredits{});
    } else {
      countdown_ = static_cast<float>(played) / static_cast<float>(delay_us);
    }
  }
  visible_ = key_ && (countdown_ >= 0.0F || (choice.button && (offer_ > 0.0F || bar_shown)));
  // Bar hidden, Controls recomposes nothing: the button requests its frames itself, at ~60 Hz.
  // A countdown frozen by a pause, or the button still at full opacity, asks for none.
  const bool changed = offer_ != drawn_offer_ || countdown_ != drawn_countdown_;
  if (!(arrived && key_) && !card_changed && (!changed || now_us - drawn_us_ < kUiFrameUs)) return false;
  drawn_us_ = now_us;
  drawn_offer_ = offer_;
  drawn_countdown_ = countdown_;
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
