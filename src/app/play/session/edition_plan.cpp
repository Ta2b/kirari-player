// Playing an ordered edition; the contract is in edition_plan.h.
#include "app/play/session/edition_plan.h"

namespace kirari::app::play {

bool EditionPlan::inside(std::size_t index, std::int64_t pts_us, std::int64_t period_us) const {
  const PlayPart& part = parts_[index];
  return pts_us >= part.start_us - period_us && pts_us < part.end_us;
}

std::optional<std::int64_t> EditionPlan::seek(std::int64_t target_us) {
  if (!active()) return target_us;
  entered_ = false;
  jumped_ = false;
  // The current part first: a range used twice (a theme) keeps its place in the edition.
  if (inside(index_, target_us, 0)) return target_us;
  for (std::size_t n = 0; n < parts_.size(); ++n) {
    if (inside(n, target_us, 0)) {
      index_ = n;
      return target_us;
    }
  }
  std::optional<std::size_t> next;
  for (std::size_t n = 0; n < parts_.size(); ++n) {
    if (parts_[n].start_us > target_us && (!next || parts_[n].start_us < parts_[*next].start_us)) next = n;
  }
  if (!next) return std::nullopt;
  index_ = *next;
  return parts_[index_].start_us;
}

namespace {
constexpr std::int64_t kTimestampRoundingUs = 1'000;
}  // namespace

EditionPlan::Step EditionPlan::shown(std::int64_t pts_us, std::int64_t period_us) {
  if (!active()) return {};
  if (!entered_) {
    if (inside(index_, pts_us, period_us)) {
      entered_ = true;
      jumped_ = false;
    } else if (!jumped_) {
      // The file's start is not the edition's, or the shown frame is outside the part.
      jumped_ = true;
      return Jump{parts_[index_].start_us};
    } else {
      return {};  // the jump has no frame yet
    }
  }
  const PlayPart& part = parts_[index_];
  // Matroska rounds timestamps to the millisecond: the part's last frame can fall up to 1 ms short of where
  // the nominal period puts it, and is still its last.
  if (part.end_us == PlayPart::kToEnd || pts_us + period_us + kTimestampRoundingUs < part.end_us) return {};
  return next();
}

EditionPlan::Step EditionPlan::next() {
  if (index_ + 1 >= parts_.size()) return End{};
  const std::int64_t end_us = parts_[index_].end_us;
  ++index_;
  // The next part extends this one in the file: playback continues without a seek.
  if (parts_[index_].start_us == end_us) return {};
  entered_ = false;
  jumped_ = true;
  return Jump{parts_[index_].start_us};
}

std::size_t EditionPlan::last_extending() const {
  std::size_t last = index_;
  while (last + 1 < parts_.size() && parts_[last + 1].start_us == parts_[last].end_us) ++last;
  return last;
}

std::int64_t EditionPlan::end_us() const {
  return active() && entered_ ? parts_[last_extending()].end_us : PlayPart::kToEnd;
}

EditionPlan::Step EditionPlan::over() {
  if (!active()) return End{};
  index_ = last_extending();
  return next();
}

}  // namespace kirari::app::play
