// The known cuts of the shots; the contract is in cut_book.h.
#include "chain/plan/cut_book.h"

#include <algorithm>
#include <memory>
#include <utility>

namespace kirari::app::play {
namespace {

const media::Shot* shot_of(std::span<const media::Shot> shots, std::int64_t pts_us) {
  const auto after = std::ranges::upper_bound(shots, pts_us, {}, &media::Shot::start_us);
  if (after == shots.begin()) return nullptr;
  const media::Shot& shot = *(after - 1);
  return pts_us < shot.end_us ? &shot : nullptr;
}

}  // namespace

std::optional<bool> known_cut(std::span<const media::Shot> shots, std::int64_t a_us, std::int64_t b_us) {
  if (b_us <= a_us) return std::nullopt;
  const media::Shot* a = shot_of(shots, a_us);
  const media::Shot* b = shot_of(shots, b_us);
  if (a == nullptr || b == nullptr) return std::nullopt;
  if (a == b) {
    // A cut erased inside the shot to keep it long enough may lie between them, and an impact is as far from
    // the drawings around it as another shot: unknown.
    const bool jumps = std::ranges::any_of(a->impacts, [&](const media::ShotImpact& impact) {
      return b_us >= impact.from_us && a_us < impact.until_us;
    });
    return a->cut_inside || jumps ? std::nullopt : std::optional(false);
  }
  // Between a and b, each shot must start at a known cut: the last one is enough to say "cut", but an
  // intermediate shot without a known cut leaves a hole in the timeline.
  for (const media::Shot* s = a + 1; s <= b; ++s) {
    if (s->start_us != (s - 1)->end_us || !s->cut_before) return std::nullopt;
  }
  return true;
}

void CutBook::set_shots(std::span<const media::Shot> shots) {
  set_shots(std::make_shared<const std::vector<media::Shot>>(shots.begin(), shots.end()));
}

void CutBook::set_shots(std::shared_ptr<const std::vector<media::Shot>> shots) {
  const std::scoped_lock lock(mutex_);
  shots_ = std::move(shots);
}

std::optional<bool> CutBook::cut_between(std::int64_t a_us, std::int64_t b_us) const {
  const std::scoped_lock lock(mutex_);
  if (!shots_) return std::nullopt;
  return known_cut(*shots_, a_us, b_us);
}

bool CutBook::active() const {
  const std::scoped_lock lock(mutex_);
  return shots_ && !shots_->empty();
}

}  // namespace kirari::app::play
