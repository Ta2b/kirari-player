// The interpolation plan of a pair: the contract is in rife_plan.h.
#include "chain/run/rife_plan.h"

#include <algorithm>

#include "kernels/spec/detect.h"

namespace kirari::app::play {

namespace {

// The score relative to the area outside black bars: the bars, identical from one frame to the next, dilute
// it.
double useful_score(const gpu::PairScores& scores, double useful_area) {
  return scores.scene_score / std::clamp(useful_area, 0.25, 1.0);
}

}  // namespace

bool measured_cut(const PairFacts& facts) {
  return facts.scores && kernels::is_scene_cut(useful_score(*facts.scores, facts.useful_area));
}

bool pair_cut(const PairFacts& facts) {
  const bool measured = measured_cut(facts);
  if (facts.known_cut && *facts.known_cut) {
    if (!facts.scores) return true;
    // A shot cut on two almost identical frames is an effect (flash, smoke): no cut. The floor is compared
    // with the relative score, like the measurement, and never undoes a measured cut.
    return measured || useful_score(*facts.scores, facts.useful_area) >= kPlanCutFloor;
  }
  // "Same shot" according to the pre-analysis does not win over an isolated cut measured by RIFE; it wins
  // over a burst (CutBurst).
  if (facts.known_cut.has_value() && facts.cut_burst) return false;
  return measured;
}

bool pair_held(const PairFacts& facts) {
  if (!facts.scores) return false;
  return kernels::is_held(facts.scores->worst_block);
}

bool rife_runs(const PairFacts& facts) {
  if (facts.factor <= 1 || facts.factor > kMaxRifeFactor || !facts.same_epoch) return false;
  if (facts.gap_us <= 0 || facts.gap_us > kMaxPairGapUs || !facts.scores) return false;
  return !pair_cut(facts) && !pair_held(facts);
}

}  // namespace kirari::app::play
