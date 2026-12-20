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

// Scene cut. For each luma pixel of the source (unpadded):
//   d = |a − b| × (1 / peak), a and b in float, peak = max_code of the format (255 in 8 bits,
//   65472 in P010, 65535 in 16 bits, 1023 in LSB-aligned 10 bits);
//   score = Σ d / (w × h): the source's area. Dividing by RIFE's padded area (rounded to 64) raised
//   the effective threshold depending on the size: 0.1209 at 1080p, 0.1280 at 720p, 0.1365 on a DVD;
//   cut if score > 0.1191, strictly: the former 0.120 over the padded area at 1080p (1920 × 1088), which
//   stays identical. 0.150 missed clean cuts (0.123 to 0.145, rife_plan.h); playback also relates
//   the score to the area outside black bars.
inline constexpr double kSceneCutThreshold = 0.1191;

constexpr float scene_norm(Format f) {
  return 1.0F / static_cast<float>(max_code(f));
}

constexpr bool is_scene_cut(double score) {
  return score > kSceneCutThreshold;
}

// Held drawings. 16 × 16 luma blocks from (0, 0), truncated at the edges:
//   s = Σ |a − b| in integers, n = pixels of the block;
//   deviation = trunc(s × (256 / unit) / n), in 1/256 of an 8-bit level (unit = level_unit);
//   worst = max of the deviations; held if worst × 100 ≤ threshold × 256, threshold in hundredths of a level.
// 16 and not 32: at 32 × 32, a distant blink or a changing digit was diluted under the threshold.
inline constexpr int kHeldBlock = 16;
inline constexpr std::uint32_t kHeldThreshold = 70;   // 0.70 of an 8-bit level
inline constexpr std::uint32_t kHeldNoiseFloor = 40;  // 0.40: within the noise, never by default

constexpr std::uint32_t held_scale(Format f) {
  return 256U / level_unit(f);
}

constexpr bool is_held(std::uint32_t worst_block, std::uint32_t threshold = kHeldThreshold) {
  return std::uint64_t{worst_block} * 100U <= std::uint64_t{threshold} * 256U;
}

// The measurement the player actually makes. It does not compare the YUV codes above but the RGB it ingested
// (rgb_pair_diff.comp on the Vulkan side, pair_diff on the CUDA side):
//   Y  = kr R + (1 − kr − kb) G + kb B in float, with the source's coefficients (those of the ingestion), on
//   both backends; s  = Σ |Ya − Yb| over a 16 × 16 block truncated at the edges, reduced in float; total = Σ
//   of the blocks' s, in double on the host; cut score = total × (levels / 255) / (w × h); worst block = max
//   of trunc(s / n × levels × 256), n = pixels of the block;
// levels = pair_levels(source range): the ingested RGB keeps the scale of the source's range, which a step of
// 219 (limited) or 255 (full) brings back to 8-bit levels. Taking 219 in full range gave a score 14.1 % too
// low (0.168 instead of 0.196) and a worst block likewise. The thresholds above apply to these values.
// Reference: ref::pair_scores; tests: tests/unit/kernels/detect_test.cpp,
// tests/unit/vk_compute/detect_test.cpp.
constexpr float pair_levels(Range range) {
  return range == Range::Full ? 255.0F : 219.0F;
}

constexpr double pair_scene_score(double total, float levels, double area) {
  return total * (static_cast<double>(levels) / 255.0) / area;
}

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
