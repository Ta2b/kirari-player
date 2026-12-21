// Interpolation plan of a source pair (a, b) in the gpu stage (upscale_stage.h): whether RIFE (or another
// interpolation engine) runs on it. The output instants come from core/cadence.h.
//
// RIFE does not run on a pair that does not move or that cuts:
//   - scene cut (score > kSceneCutThreshold, kernels/spec/detect.h): blending two shots makes a ghost;
//   - held drawing (worst 16 × 16 block under 0.70 level, kHeldThreshold): interpolating a frame with itself
//     gives the same frame again, at the cost of RIFE;
//   - zero, negative pts gap or one longer than kMaxPairGapUs (hole, resume);
//   - no source a in the same epoch (start, seek).
// b then goes out alone, and the display keeps a until its pts. In animation on twos or threes, most pairs
// are held: RIFE costs nothing there.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "core/cadence.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

// The factor that one pair of the cadence accumulator holds (and the ring, RingStage::kMaxOutputs).
inline constexpr auto kMaxRifeFactor = static_cast<std::uint32_t>(core::kMaxInstantsPerPair);
inline constexpr std::int64_t kMaxPairGapUs = 250'000;

struct PairFacts {
  std::uint32_t factor = 1;               // ×N requested, rounded up; 1: no interpolation
  bool same_epoch = false;                // a exists and belongs to b's epoch
  std::int64_t gap_us = 0;                // pts(b) − pts(a)
  std::optional<gpu::PairScores> scores;  // measurements of the pair; absent: not measured
  // The cut according to the shots of the pre-analysis (cut_book.h, --shot-cuts); nothing: the measurement
  // decides.
  std::optional<bool> known_cut;
  // The share of the image outside black bars (grade analysis); RIFE's score, measured over the whole image,
  // is made relative to it. 1: no known bars.
  double useful_area = 1.0;
  // A cut measured by RIFE less than kCutBurstUs before the pair (CutBurst).
  bool cut_burst = false;
};

// RIFE cuts in bursts. A real cut that the pre-analysis misses is an isolated pair; fast motion or an effect
// (smoke, flashes, pan) makes RIFE pass the threshold on almost every moving pair, for seconds, in a shot the
// pre-analysis says is continuous. Each false cut leaves b alone and makes N restart from the prior: the rate
// falls toward that of the source. When the shots say "same shot", only the first measured cut of a burst
// counts (the guard against missed cuts); the following ones, less than kCutBurstUs after the previous one,
// are motion. Held drawings between two moving pairs do not break the burst: only the time of the last
// measured cut counts.
inline constexpr std::int64_t kCutBurstUs = 500'000;

class CutBurst {
 public:
  // True if a measured cut started before left_us, at most kCutBurstUs before. Strictly before: reading the
  // same pair again (or a pair measured ahead) does not count it against itself, and going back (seek,
  // reload) forgets the burst; a jump forward of less than kCutBurstUs keeps it, harmlessly.
  bool after_cut(std::int64_t left_us) const {
    return last_us_ && *last_us_ < left_us && left_us - *last_us_ <= kCutBurstUs;
  }
  // The pair that starts at left_us, cut or not according to the measurement alone (measured_cut).
  void note(std::int64_t left_us, bool measured) {
    if (measured) last_us_ = left_us;
  }

 private:
  std::optional<std::int64_t> last_us_;
};

// A shot cut is only kept if RIFE's measurement, relative to the area outside black bars, exceeds this floor.
// Read over 30 disagreements judged frame by frame: the real cuts that RIFE missed had 0.123 to 0.145, the
// false shot cuts under 0.08 were all effects.
inline constexpr double kPlanCutFloor = 0.09;

// True if the pair spans a cut: a shot cut above the floor, or RIFE's measurement (either one), except a
// measurement in a burst within a shot the shots say is continuous (CutBurst).
bool pair_cut(const PairFacts& facts);
// The cut according to the measurement alone, the score relative to the area outside black bars: what the
// disagreement log compares with the shots (on the raw score, any video with bars would count false
// disagreements).
bool measured_cut(const PairFacts& facts);

// Held drawing: the worst 16 × 16 block under kHeldThreshold (kernels/spec/detect.h). Measurements present.
bool pair_held(const PairFacts& facts);

// True if interpolation runs on the pair; otherwise b goes out alone.
bool rife_runs(const PairFacts& facts);

// Smooth ("Smooth held drawings", --smooth-drawings): a drawing held for n sources (a, then n - 1 copies,
// then a new b), from 2 to kSmoothMaxHold, blends into a single motion from a to b. The pair of rank k in the
// hold (0: (a, first copy); n - 1: (last copy, b)) gives at its instant t the position u = (k + t) / n
// between a and b: linear over the whole hold, continuous from one pair to the next. A longer hold keeps the
// rhythm of the sources (an intended pose, not a drawing on twos or threes).
inline constexpr std::uint32_t kSmoothMaxHold = 6;
constexpr double smooth_hold_u(double t, std::uint32_t rank, std::uint32_t hold) {
  return (static_cast<double>(rank) + t) / static_cast<double>(hold);
}
// The frames in flight that the stage holds in addition for Smooth (RingStage, extra_frames): the head waits
// for kSmoothMaxHold - 1 following ones, where kMaxFrames provides for one.
constexpr std::size_t smooth_extra_frames(bool smooth) {
  return smooth ? std::size_t{kSmoothMaxHold} - 2 : 0;
}

// Drawing held before the pair (the previous pair did not move): RIFE with poses has nothing to compute (zero
// previous motion, kernels/spec/poses.h: a holds until 1/2, then b appears). Before 1/2: the instant is a,
// already on screen (Before); at 1/2 and after: b (After).
enum class PoseCopy : std::uint8_t { None, Before, After };
constexpr PoseCopy poses_copy(bool keep_poses, bool before_still, float t) {
  if (!keep_poses || !before_still) return PoseCopy::None;
  return t < 0.5F ? PoseCopy::Before : PoseCopy::After;
}

// Instants derived from the middle on a pair that moves a lot (PlaySettings::strong_middle). The middle
// extended up to t moves each point by 2·|t − ½| times the pair's motion (warp_blend_at,
// kernels/spec/warp.h); a calm pair already accepts up to single_run (kSingleRunMotion720 at RIFE's height)
// toward its edges. The instant is derived from the middle as long as this extension stays under single_run,
// and RIFE runs again beyond. pair_motion and single_run in RIFE pixels.
constexpr bool middle_reaches(float pair_motion, float t, float single_run) {
  const float from_middle = t < 0.5F ? 0.5F - t : t - 0.5F;
  return 2.0F * from_middle * pair_motion < single_run;
}

}  // namespace kirari::app::play
