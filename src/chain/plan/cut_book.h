// A single source of truth for cuts: the shots of the pre-analysis
// (media/shot_timeline.h), which main gives to the book, say whether a frame pair (a, b) spans a cut. When
// the timeline covers the pair, interpolation takes its answer and RIFE's measurement only reports
// disagreements; outside the timeline (not analyzed yet, analysis start without a known cut), nothing: the
// measurement decides. The ring grade also reads there the start of each shot, where its temporal memory
// starts over. Empty book (no pre-analysis yet): the measurement decides alone.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include "media/shot_cutter.h"

namespace kirari::app::play {

// The shots' answer for the pair (a, b], a < b: true if b is in a shot that starts at a real cut after a,
// false if a and b are in the same shot, nothing if one of the two is in no shot, if b's shot starts without
// a known cut (analysis start), if their shot holds a cut erased to keep it long enough (Shot::cut_inside) or
// if the pair touches images that jumped out of it (Shot::impacts).
std::optional<bool> known_cut(std::span<const media::Shot> shots, std::int64_t a_us, std::int64_t b_us);

class CutBook {
 public:
  void set_shots(std::span<const media::Shot> shots);
  // The shots shared with the timeline (ShotTimeline::shots_snapshot), without a copy.
  void set_shots(std::shared_ptr<const std::vector<media::Shot>> shots);
  std::optional<bool> cut_between(std::int64_t a_us, std::int64_t b_us) const;
  bool active() const;

 private:
  mutable std::mutex mutex_;
  std::shared_ptr<const std::vector<media::Shot>> shots_;
};

}  // namespace kirari::app::play
