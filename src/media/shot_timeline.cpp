// The shot timeline (shot_timeline.h): a shot added without erasing its neighbors, flash sequences merged,
// the shot of an instant with its interpolated fade.
#include "media/shot_timeline.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <memory>
#include <utility>

namespace kirari::media {
namespace {

bool overlaps(const Shot& a, const Shot& b) {
  return a.start_us < b.end_us && b.start_us < a.end_us;
}

float lerp(float a, float b, float t) {
  return a + (b - a) * t;
}

ShotStats blend(const ShotStats& a, const ShotStats& b, float t) {
  return ShotStats{.mean = lerp(a.mean, b.mean, t),
                   .p05 = lerp(a.p05, b.p05, t),
                   .p50 = lerp(a.p50, b.p50, t),
                   .p95 = lerp(a.p95, b.p95, t),
                   .p995 = lerp(a.p995, b.p995, t),
                   .dark = lerp(a.dark, b.dark, t),
                   .bright = lerp(a.bright, b.bright, t),
                   .blue = lerp(a.blue, b.blue, t),
                   .chroma = lerp(a.chroma, b.chroma, t),
                   .lit = lerp(a.lit, b.lit, t),
                   .apl_nits = lerp(a.apl_nits, b.apl_nits, t)};
}

}  // namespace

// --- Adding a shot ---

// The shots that can touch [from_us, to_us): from the one that ends after from_us (shots are sorted and do
// not overlap, their ends are sorted too) to the one that starts before to_us. A binary search instead of a
// walk through the whole timeline at each addition.
std::pair<std::size_t, std::size_t> ShotTimeline::window(std::int64_t from_us, std::int64_t to_us) const {
  const auto first =
      std::ranges::partition_point(shots_, [from_us](const Shot& s) { return s.end_us <= from_us; });
  const auto last = std::ranges::partition_point(first, shots_.end(),
                                                 [to_us](const Shot& s) { return s.start_us < to_us; });
  return {static_cast<std::size_t>(first - shots_.begin()), static_cast<std::size_t>(last - shots_.begin())};
}

void ShotTimeline::add(const Shot& found) {
  constexpr std::int64_t kEdgeUs = 250'000;
  const std::scoped_lock lock(mutex_);
  const auto [from, to] = window(found.start_us, found.end_us);
  // A shot that overflows by a few images onto an already found neighbor (the analysis stopped at the
  // entrance of a known zone) stops at it instead of replacing it.
  Shot shot = found;
  for (std::size_t i = from; i < to; ++i) {
    const Shot& s = shots_[i];
    if (!overlaps(s, shot) || (s.start_us >= shot.start_us && s.end_us <= shot.end_us)) continue;
    if (std::min(s.end_us, shot.end_us) - std::max(s.start_us, shot.start_us) >= kEdgeUs) continue;
    if (s.start_us > shot.start_us) {
      shot.end_us = s.start_us;
    } else {
      shot.start_us = s.end_us;
    }
  }
  if (shot.end_us <= shot.start_us) return;
  // A shot cut by a start mid-video does not replace a whole shot already found: it only keeps the part that
  // overlaps nothing (dropped whole, it would forever leave the gap of a shot closed at a jump's boundary). A
  // whole shot replaces those it covers (the same zone, analyzed again after a jump).
  if (!shot.cut_before) {
    for (std::size_t i = from; i < to; ++i) {
      const Shot& s = shots_[i];
      if (!overlaps(s, shot)) continue;
      if (s.start_us <= shot.start_us) {
        shot.start_us = s.end_us;
      } else {
        shot.end_us = s.start_us;
      }
      if (shot.end_us <= shot.start_us) return;
    }
  }
  // A neighbor the shot only partly covers keeps the part it does not cover (erased whole, it would leave a
  // gap the analysis only takes up once). Its part after the shot no longer starts at a known cut.
  for (std::size_t i = to; i-- > from;) {
    Shot& s = shots_[i];
    if (!overlaps(s, shot)) continue;
    const bool before = s.start_us < shot.start_us;
    const bool after = s.end_us > shot.end_us;
    if (before && after) {
      Shot tail = s;
      tail.start_us = shot.end_us;
      tail.cut_before = false;
      s.end_us = shot.start_us;
      shots_.insert(shots_.begin() + static_cast<std::ptrdiff_t>(i) + 1, tail);
      serials_.insert(serials_.begin() + static_cast<std::ptrdiff_t>(i) + 1, next_serial_++);
    } else if (before) {
      s.end_us = shot.start_us;
    } else if (after) {
      s.start_us = shot.end_us;
      s.cut_before = false;
    } else {
      shots_.erase(shots_.begin() + static_cast<std::ptrdiff_t>(i));
      serials_.erase(serials_.begin() + static_cast<std::ptrdiff_t>(i));
    }
  }
  const auto at = std::ranges::upper_bound(shots_, shot.start_us, {}, &Shot::start_us);
  const auto index = at - shots_.begin();
  shots_.insert(at, shot);
  serials_.insert(serials_.begin() + index, next_serial_++);
  ++version_;
  ++shots_version_;
}

void ShotTimeline::open_on_cut(std::int64_t cut_us, std::int64_t end_us) {
  const std::scoped_lock lock(mutex_);
  const auto shot = std::ranges::lower_bound(shots_, cut_us, {}, &Shot::start_us);
  if (shot == shots_.end() || shot->start_us >= end_us) return;
  // Known already: the same image, which two passes can date a few milliseconds apart (PulldownClock, until
  // two images tell).
  constexpr std::int64_t kSameImageUs = 21'000;
  if (shot->cut_before && shot->start_us - cut_us <= kSameImageUs) return;
  shot->cut_inside = shot->cut_inside || shot->cut_before;  // another cut, one to three images later
  shot->start_us = cut_us;
  shot->cut_before = true;
  ++version_;
  ++shots_version_;
}

// --- Flash sequences ---

void ShotTimeline::add_flash(FlashSpan span) {
  if (span.until_us <= span.from_us) return;
  const std::scoped_lock lock(mutex_);
  for (std::size_t i = flashes_.size(); i-- > 0;) {
    const FlashSpan& known = flashes_.at(i);
    if (known.until_us < span.from_us || span.until_us < known.from_us) continue;
    if (known.from_us <= span.from_us && known.until_us >= span.until_us) return;  // already known
    span = {.from_us = std::min(span.from_us, known.from_us),
            .until_us = std::max(span.until_us, known.until_us)};
    flashes_.erase(flashes_.begin() + static_cast<std::ptrdiff_t>(i));
  }
  flashes_.insert(std::ranges::upper_bound(flashes_, span.from_us, {}, &FlashSpan::from_us), span);
  ++version_;
}

bool ShotTimeline::flashing(std::int64_t pts_us) const {
  const std::scoped_lock lock(mutex_);
  const auto after = std::ranges::upper_bound(flashes_, pts_us, {}, &FlashSpan::from_us);
  return after != flashes_.begin() && pts_us < std::prev(after)->until_us;
}

std::vector<FlashSpan> ShotTimeline::flashes() const {
  const std::scoped_lock lock(mutex_);
  return flashes_;
}

void ShotTimeline::add_dims(std::span<const FlashDim> dims) {
  if (dims.empty()) return;
  const std::scoped_lock lock(mutex_);
  for (const FlashDim& dim : dims) {
    const auto at = std::ranges::lower_bound(dims_, dim.pts_us, {}, &FlashDim::pts_us);
    if (at != dims_.end() && at->pts_us == dim.pts_us) {
      // A pass that decodes the zone again starts from a limiter without history: it keeps the darker gain.
      *at = darker(*at, dim);
    } else {
      dims_.insert(at, dim);
    }
  }
  ++version_;
}

std::optional<FlashDim> ShotTimeline::dim_at(std::int64_t pts_us) const {
  const std::scoped_lock lock(mutex_);
  return dim_in(dims_, pts_us);
}

std::vector<FlashDim> ShotTimeline::dims() const {
  const std::scoped_lock lock(mutex_);
  return dims_;
}

void ShotTimeline::set_dims_pending(std::optional<std::int64_t> pending_us) {
  const std::scoped_lock lock(mutex_);
  dims_pending_ = pending_us;
}

bool ShotTimeline::dims_settled(std::int64_t pts_us) const {
  const std::scoped_lock lock(mutex_);
  return !dims_pending_ || pts_us < *dims_pending_;
}

// --- Versions and reading ---

std::uint64_t ShotTimeline::version() const {
  const std::scoped_lock lock(mutex_);
  return version_;
}

std::uint64_t ShotTimeline::shots_version() const {
  const std::scoped_lock lock(mutex_);
  return shots_version_;
}

std::shared_ptr<const std::vector<Shot>> ShotTimeline::shots_snapshot() const {
  const std::scoped_lock lock(mutex_);
  if (!snapshot_ || snapshot_version_ != shots_version_) {
    snapshot_ = std::make_shared<const std::vector<Shot>>(shots_);
    snapshot_version_ = shots_version_;
  }
  return snapshot_;
}

std::optional<ShotAt> ShotTimeline::at(std::int64_t pts_us) const {
  const std::scoped_lock lock(mutex_);
  const auto after = std::ranges::upper_bound(shots_, pts_us, {}, &Shot::start_us);
  if (after == shots_.begin()) return std::nullopt;
  const auto index = static_cast<std::size_t>(after - shots_.begin()) - 1;
  const Shot& shot = shots_.at(index);
  if (pts_us >= shot.end_us) return std::nullopt;
  ShotAt found{.start_us = shot.start_us,
               .end_us = shot.end_us,
               .serial = serials_.at(index),
               .stats = shot.first,
               .fade = shot.fade,
               .cut_before = shot.cut_before};
  if (shot.fade) {
    // The part where the light changes; the whole shot if it is not known.
    const bool ramp = shot.ramp_to_us > shot.ramp_from_us;
    const std::int64_t from = ramp ? shot.ramp_from_us : shot.start_us;
    const std::int64_t to = ramp ? shot.ramp_to_us : shot.end_us;
    const auto t =
        static_cast<float>(pts_us - from) / static_cast<float>(std::max<std::int64_t>(to - from, 1));
    found.stats = blend(shot.first, shot.last, std::clamp(t, 0.0F, 1.0F));
  }
  return found;
}

std::int64_t ShotTimeline::analyzed_until(std::int64_t pts_us) const {
  const std::scoped_lock lock(mutex_);
  std::int64_t until = pts_us;
  // The shots are sorted and do not overlap: their ends are sorted too. Called at each turn of the analysis
  // loop, it starts at the first shot that ends after pts_us rather than at the start of the film.
  for (auto s = std::ranges::upper_bound(shots_, until, {}, &Shot::end_us); s != shots_.end(); ++s) {
    if (s->end_us <= until) continue;
    if (s->start_us > until) break;
    until = s->end_us;
  }
  return until;
}

std::int64_t ShotTimeline::first_gap_us() const {
  constexpr std::int64_t kSlackUs = 100'000;
  const std::scoped_lock lock(mutex_);
  std::int64_t until = origin_us_;
  // The shots that end before the origin change nothing: skipped by a search (sorted ends).
  for (auto s = std::ranges::upper_bound(shots_, until, {}, &Shot::end_us); s != shots_.end(); ++s) {
    if (s->start_us > until + kSlackUs) break;
    until = std::max(until, s->end_us);
  }
  return until;
}

void ShotTimeline::set_origin_us(std::int64_t pts_us) {
  const std::scoped_lock lock(mutex_);
  origin_us_ = std::max<std::int64_t>(pts_us, 0);
}

std::int64_t ShotTimeline::end_us() const {
  const std::scoped_lock lock(mutex_);
  return shots_.empty() ? 0 : shots_.back().end_us;
}

std::size_t ShotTimeline::size() const {
  const std::scoped_lock lock(mutex_);
  return shots_.size();
}

std::vector<Shot> ShotTimeline::shots() const {
  const std::scoped_lock lock(mutex_);
  return shots_;
}

}  // namespace kirari::media
