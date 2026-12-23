// The "Skip opening" button and automatic skipping (skip_offer.h).
#include "app/play/ui/skip_offer.h"

#include <algorithm>
#include <utility>

#include "app/play/session/chapters.h"

namespace kirari::app::play {
namespace {

constexpr std::int64_t kPlaybackSlackUs = 250'000;

// The playback between two frames elapsed_us apart. A step forward no longer than the time elapsed (with a
// frame of margin) is playback; a jump (an arrow key, a click on the bar) or a step back is a seek and does
// not bring the skip closer. Nothing while either frame has no position (kNoPts).
std::int64_t played_step(std::int64_t from_us, std::int64_t to_us, std::int64_t elapsed_us) {
  if (from_us == kNoPts || to_us == kNoPts) return 0;
  const std::int64_t step = to_us - from_us;
  return step > 0 && step <= elapsed_us + kPlaybackSlackUs ? step : 0;
}

}  // namespace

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
    played_us_ = 0;
    cancelled_ = false;
  } else {
    if (!choice.menu_open)
      played_us_ += played_step(last_position_us_, view.position_us, now_us - last_now_us_);
  }
  last_position_us_ = view.position_us;
  last_now_us_ = now_us;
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
  if (played_us_ < delay_us) {
    countdown_ = static_cast<float>(played_us_) / static_cast<float>(delay_us);
    left_us_ = delay_us - played_us_;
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
