// Contract of an image's analysis for the grade (analysis v2): a single definition, measured by the shot
// pre-analysis on the host (media/shot_probe.h) and by the GLSL kernel at ingestion (frame_stats.comp), the
// reference being kernels/ref/frame_stats.cpp.
//
// Measured points: a grid of kGridW × kGridH points of the non-linear RGB image (R'G'B' in [0, 1]), point
// (gx, gy) read at x = min((2 gx + 1) W / (2 kGridW), W − 1), likewise in y. Black bars: the grid's columns
// and rows whose gamma luma stays under kBarLuma, from each edge; kept whole if the rest is less than a
// quarter of the grid.
//
// Two scales:
// - gamma, that of app::play::SceneStats: BT.709 luma of the encoded channels, histogram of kLumaBins bins,
//   kZones × kZones grid of mean lumas, mean blue and chroma;
// - linear: the decoded signal in cd/m² (SDR: BT.1886 γ 2.4 black 0, white kSdrWhiteNits; PQ: ST 2084; HLG:
//   inverse OETF then OOTF at kHlgPeakNits). maxRGB in the source's primaries, I of ICtCp (BT.2100, on the
//   BT.2020 primaries, SDR converted from BT.709); histograms of kLinearBins bins over the PQ code of maxRGB
//   (a PQ source: its largest encoded channel) and over I; APL (average luminance); shares of bright area,
//   isolated highlights and skin.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

namespace kirari::kernels {

enum class FrameTransfer : std::uint8_t { Sdr, Pq, Hlg };

namespace frame_stats {

inline constexpr int kGridW = 128;
inline constexpr int kGridH = 72;
inline constexpr int kLumaBins = 64;
inline constexpr int kLinearBins = 128;
inline constexpr int kZones = 4;
inline constexpr std::size_t kZoneCells = static_cast<std::size_t>(kZones) * kZones;
// Black-bar threshold, judged image by image. Known limit, threshold not measured on night shots: a side that
// is dark without being black (luma under this threshold over a whole column or row) is taken for a bar and
// leaves the analysis. Tuning it, or reading the bars from the shot pre-analysis, needs a measurement on a
// card, not a number set blindly.
inline constexpr float kBarLuma = 0.03F;
inline constexpr float kSdrWhiteNits = 203.0F;  // SDR paper white (BT.2408)
inline constexpr float kHlgPeakNits = 1000.0F;
// Bright area: maxRGB above kBrightNits.
inline constexpr float kBrightNits = 100.0F;
// Isolated highlight: maxRGB above kBrightNits and at least kIsolatedRatio times the mean maxRGB of its eight
// grid neighbors (clamped to the frame outside bars).
inline constexpr float kIsolatedRatio = 2.0F;
// Skin (on R'G'B'): r > g > b, r ≥ kSkinMinRed, hue (g − b) / (r − b) in [kSkinHueLo, kSkinHueHi], saturation
// (r − b) / r in [kSkinSatLo, kSkinSatHi].
inline constexpr float kSkinMinRed = 0.25F;
inline constexpr float kSkinHueLo = 0.25F;
inline constexpr float kSkinHueHi = 0.75F;
inline constexpr float kSkinSatLo = 0.12F;
inline constexpr float kSkinSatHi = 0.65F;
// Percentiles of maxRGB returned, in percent.
inline constexpr std::array<float, 6> kPercentiles{1.0F, 5.0F, 50.0F, 95.0F, 99.0F, 99.9F};

}  // namespace frame_stats

// What the kernel and the reference count, on the points outside bars. Fixed layout, read as is from the
// kernel's buffer: 4-byte uint32 and float, without gaps.
struct FrameCounts {
  std::array<std::uint32_t, frame_stats::kLumaBins> luma_hist{};
  std::array<std::uint32_t, frame_stats::kLinearBins> maxrgb_hist{};
  std::array<std::uint32_t, frame_stats::kLinearBins> i_hist{};
  std::array<float, frame_stats::kZoneCells> zone_sum{};
  std::array<std::uint32_t, frame_stats::kZoneCells> zone_count{};
  std::uint32_t points = 0;
  std::uint32_t bright = 0;
  std::uint32_t highlights = 0;
  std::uint32_t skin = 0;
  float luma_sum = 0.0F;
  float blue_sum = 0.0F;
  float chroma_sum = 0.0F;
  float nits_sum = 0.0F;                         // linear luminance
  float maxrgb_sum = 0.0F;                       // linear maxRGB
  std::uint32_t x0 = 0, x1 = 0, y0 = 0, y1 = 0;  // frame outside bars, in grid points
};
static_assert(sizeof(FrameCounts) == sizeof(std::uint32_t) * (64 + 128 + 128 + 16 + 16 + 4 + 5 + 4));

// The measurements of an image, derived from FrameCounts (frame_stats_of).
struct FrameStats {
  // Gamma scale.
  std::array<float, frame_stats::kLumaBins> luma_hist{};  // shares (sum 1)
  std::array<float, frame_stats::kZoneCells> zones{};
  float mean = 0.0F;
  float blue = 0.0F;
  float chroma = 0.0F;
  // Linear scale.
  std::array<float, frame_stats::kLinearBins> maxrgb_hist{};
  std::array<float, frame_stats::kLinearBins> i_hist{};
  std::array<float, frame_stats::kPercentiles.size()> maxrgb_nits{};  // kPercentiles percentiles
  float apl_nits = 0.0F;
  float maxrgb_mean_nits = 0.0F;
  float bright = 0.0F;
  float highlights = 0.0F;
  float skin = 0.0F;
  // Frame outside bars, as shares of the image (0 to 1).
  float left = 0.0F, right = 1.0F, top = 0.0F, bottom = 1.0F;
};

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
