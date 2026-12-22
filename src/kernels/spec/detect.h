// Contract of the temporal decisions: scene cut before RIFE, and held drawings.
//
// The scene-cut metric is misc.SCDetect's. The held-drawing threshold is 0.70 8-bit level; 0.40 (the former
// default) falls into compression noise. Tests: tests/unit/kernels/detect_test.cpp.
#pragma once

#include <cstdint>

#include "kernels/spec/color.h"
#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep
#include "kernels/spec/rife.h"

namespace kirari::kernels {

// The measurement compares the RGB the player ingested, not the YUV codes (rgb_pair_diff.comp on the Vulkan
// side, pair_diff on the CUDA side):
//   Y  = kr R + (1 − kr − kb) G + kb B in float, with the source's coefficients (those of the ingestion), on
//   both backends; s  = Σ |Ya − Yb| over a 16 × 16 block from (0, 0), truncated at the edges, reduced in
//   float; total = Σ of the blocks' s, in double on the host; cut score = total × (levels / 255) / (w × h),
//   the source's area; worst block = max of trunc(s / n × levels × 256), n = pixels of the block, in 1/256 of
//   an 8-bit level;
// levels = pair_levels(source range): the ingested RGB keeps the scale of the source's range, which a step of
// 219 (limited) or 255 (full) brings back to 8-bit levels. Taking 219 in full range gave a score 14.1 % too
// low (0.168 instead of 0.196) and a worst block likewise. Reference: ref::pair_scores; tests:
// tests/unit/kernels/detect_test.cpp, tests/unit/vk_compute/detect_test.cpp.
//
// Scene cut if score > 0.1191, strictly: the former 0.120 over RIFE's padded area at 1080p (1920 × 1088),
// which stays identical; dividing by the padded area raised the effective threshold with the size (0.1280 at
// 720p, 0.1365 on a DVD). 0.150 missed clean cuts (0.123 to 0.145, rife_plan.h); playback also relates the
// score to the area outside black bars.
inline constexpr double kSceneCutThreshold = 0.1191;

constexpr bool is_scene_cut(double score) {
  return score > kSceneCutThreshold;
}

// Held drawing if worst × 100 ≤ threshold × 256, threshold in hundredths of a level. Blocks of 16 and not 32:
// at 32 × 32, a distant blink or a changing digit was diluted under the threshold.
inline constexpr int kHeldBlock = 16;
inline constexpr std::uint32_t kHeldThreshold = 70;  // 0.70 of an 8-bit level

constexpr bool is_held(std::uint32_t worst_block, std::uint32_t threshold = kHeldThreshold) {
  return std::uint64_t{worst_block} * 100U <= std::uint64_t{threshold} * 256U;
}

constexpr float pair_levels(Range range) {
  return range == Range::Full ? 255.0F : 219.0F;
}

constexpr double pair_scene_score(double total, float levels, double area) {
  return total * (static_cast<double>(levels) / 255.0) / area;
}

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
