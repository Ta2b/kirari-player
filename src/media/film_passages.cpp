// Film or video, passage by passage (film_passages.h).
#include "media/film_passages.h"

#include <utility>

#include "media/pulldown.h"

namespace kirari::media {
namespace {

// What the meter needs to conclude (TelecineMeter::verdict), and a little more: 1.5 s of a DVD, 25 MB.
constexpr std::size_t kAhead = 45;
constexpr std::size_t kCycle = 5;  // the images of a 2:3 pulldown

}  // namespace

void FilmPassages::push(FramePtr frame) {
  Ahead next{.frame = std::move(frame)};
  next.soft = repeats_field(*next.frame);
  if (const auto luma = luma_plane_of(*next.frame))
    next.change =
        meter_.push(luma->data, luma->stride, luma->width, luma->height, luma->sample_bytes, luma->bits);
  ahead_.push_back(std::move(next));
}

void FilmPassages::end() {
  ended_ = true;
}

std::optional<FilmPassages::Judged> FilmPassages::pull() {
  if (ahead_.empty() || (ahead_.size() < kAhead && !ended_)) return std::nullopt;
  if (ahead_.front().soft) {
    film_ = true;
  } else {
    // Up to the next soft image: another passage starts there.
    TelecineMeter::Count count;
    bool repeats_soon = false;
    for (std::size_t i = 0; i < ahead_.size() && !ahead_[i].soft; ++i) {
      count.add(ahead_[i].change);
      repeats_soon |= i < kCycle && ahead_[i].change == TelecineMeter::Change::Repeated;
    }
    // The count sees a change of passage coming; the repeated fields, one cycle ahead, tell where it is.
    const TelecineMeter::Verdict verdict = count.verdict();
    if (verdict == TelecineMeter::Verdict::Telecine && repeats_soon) film_ = true;
    if (verdict == TelecineMeter::Verdict::Native && !repeats_soon) film_ = false;
  }
  Judged judged{.frame = std::move(ahead_.front().frame), .film = film_};
  ahead_.pop_front();
  return judged;
}

void FilmPassages::reset() {
  *this = FilmPassages();
}

}  // namespace kirari::media
