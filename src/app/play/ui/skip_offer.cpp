// The "Skip opening" button and automatic skipping (skip_offer.h).
#include "app/play/ui/skip_offer.h"

#include <algorithm>
#include <utility>

#include "app/play/session/chapters.h"

namespace kirari::app::play {

bool SkipOffer::follow(std::int64_t now_us, const ControlsView& view, const SkipChoice& choice,
                       bool bar_shown, std::vector<Input>& actions) {
  std::optional<std::int64_t> key;
  const auto target = credits_skip_target(view.chapters, view.chapter_us(), view.duration_us);
  if (target)
    if (const auto here = chapter_at(view.chapters, view.chapter_us())) key = view.chapters[*here].start_us;
  const bool arrived = key != key_;
  if (arrived) {
    key_ = key;
    since_us_ = now_us;
    played_ = {};
    cancelled_ = false;
  }
  if (choice.menu_open)
    played_.pass(now_us, view.position_us);
  else
    played_.follow(now_us, view.position_us, view.paused);
  // The card arriving on a hidden bar asks for the frame that draws it.
  const bool card_changed = std::exchange(card_, choice.next_card) != choice.next_card;
  if (choice.next_card) {
    // Only the skip of a theme that ends the video leads to the next episode the card names. Once stopped,
    // the card leaving does not bring a countdown back on this theme.
    const bool ends_video = target && *target >= view.duration_us;
    if (!ends_video || choice.card_closed) cancelled_ = true;
    count(choice, actions);
    visible_ = false;
    offer_ = 0.0F;
    return card_changed;  // the position that moves on recomposes the card
  }
  const std::int64_t age = now_us - since_us_;
  offer_ = !key_ || age >= kOfferUs + kFadeUs
               ? 0.0F
               : std::clamp(static_cast<float>(kOfferUs + kFadeUs - age) / static_cast<float>(kFadeUs), 0.0F,
                            1.0F);
  count(choice, actions);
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

void SkipOffer::count(const SkipChoice& choice, std::vector<Input>& actions) {
  countdown_ = -1.0F;
  if (!key_ || !choice.automatic || cancelled_ || skipped_.contains(*key_)) return;
  const std::int64_t delay_us = std::int64_t{std::max(choice.delay_s, 0)} * 1'000'000;
  if (const std::int64_t played_us = played_.total_us(); played_us < delay_us) {
    countdown_ = static_cast<float>(played_us) / static_cast<float>(delay_us);
    left_us_ = delay_us - played_us;
  } else if (!choice.menu_open) {  // without a delay, there is no countdown for the open menu to stop
    skipped_.insert(*key_);
    actions.emplace_back(SkipCredits{});
  }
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
