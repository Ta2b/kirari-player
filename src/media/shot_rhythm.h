// A shot's rhythm, read ahead by the pre-analysis (media/shot_probe.h): how many of its images bring a new
// drawing (anime on ones, on twos, on threes), what share of the image moves, the grain of still areas.
// Shot-by-shot Auto (chain/plan/shot_plan.h, the --shot-plan trial, off by default) derives from it each
// shot's interpolation engine and temporal stabilization; default playback does not use it. Pure computation,
// without FFmpeg or threads.
//
// The luma of the analysis grid (kernels/spec/frame_stats.h, 128 × 72 points) gives, by blocks of 8 × 8
// points, the share of blocks that change and the grain of the others.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace kirari::media {

// Rhythm thresholds. Not measured. The measurement that would set them: on the clips of
// tools/bench/clips.toml with a known cadence (on ones, twos, threes), grain shots and sakuga, log
// rhythm_text shot by shot with the software decoder and with reduced NVDEC (--probe-nvdec), and place each
// threshold between the classes it separates on both paths. Reduced NVDEC averages the image before the grid
// samples it, the software path samples the full size: the grain differs between the two for the same video.
namespace rhythm {
inline constexpr int kBlockPoints = 8;        // side of a block, in grid points
inline constexpr float kMoveCodes = 6.0F;     // average difference |b − a| of a changing block, 8-bit codes
inline constexpr float kHeldChanged = 0.02F;  // share of changing blocks of a pair without a new drawing
// A block black in both images (black bars, black of a fade), average luma under this threshold in 8-bit
// codes: neither moving nor still, outside the shares and the grain. Counted as still, it would dilute the
// grain of a 2.39:1 source by a quarter and drop TemporalFix on its flickering shots.
inline constexpr float kBlackCodes = 3.0F;
// A strong pair: a large share of the image changes.
inline constexpr float kStrongChanged = 0.35F;
}  // namespace rhythm

// A pair of consecutive images of a shot.
struct RhythmPair {
  // The share of blocks whose average difference reaches kMoveCodes, black ones excluded; the others are
  // still.
  float changed = 0.0F;
  float grain = 0.0F;  // average difference |b − a| of still blocks, 8-bit codes (grain, compression)
  friend bool operator==(const RhythmPair&, const RhythmPair&) = default;
};

// The pair (previous, luma) measured on the grid: two images of width × height lumas in [0, 1]. Nothing if
// the sizes differ or are empty. Blocks black in both images (kBlackCodes) do not count; an all-black pair
// changes nothing (changed and grain at 0).
std::optional<RhythmPair> rhythm_pair_of(std::span<const float> previous, std::span<const float> luma,
                                         int width, int height);

// A shot's rhythm: averages of its pairs, the first excluded (it straddles the cut).
struct ShotRhythm {
  std::uint32_t pairs = 0;
  std::uint32_t held = 0;    // pairs without a new drawing
  std::uint32_t strong = 0;  // strong pairs (sakuga, large motion)
  float changed = 0.0F;      // average share of changing blocks, pairs with a new drawing
  float grain = 0.0F;        // average grain of still blocks, 8-bit codes
  float still = 0.0F;        // average share of still blocks, all pairs
  friend bool operator==(const ShotRhythm&, const ShotRhythm&) = default;
};

// A pair without a new drawing: almost no block changes.
bool held_pair(const RhythmPair& pair);
bool strong_pair(const RhythmPair& pair);

// Images per drawing: 1 (anime on ones), 2, 3…; 0 without a pair. Average over the shot: pairs / (pairs −
// held).
float drawing_cadence(const ShotRhythm& rhythm);

// The sums of a current shot (media/shot_cutter.h).
class RhythmTotals {
 public:
  void add(const RhythmPair& pair);
  ShotRhythm rhythm() const;
  std::uint32_t pairs() const { return pairs_; }

 private:
  std::uint32_t pairs_ = 0, held_ = 0, strong_ = 0;
  double changed_ = 0.0, grain_ = 0.0, still_ = 0.0;
};

// The grid luma of an image, for the next pair (media/shot_measure.cpp). Keeps the previous one: push returns
// the pair (previous, luma), nothing for the first image or after reset (a jump).
class RhythmProbe {
 public:
  std::optional<RhythmPair> push(std::vector<float> luma, int width, int height);
  void reset() { previous_.clear(); }

 private:
  std::vector<float> previous_;
  int width_ = 0;
  int height_ = 0;
};

}  // namespace kirari::media
