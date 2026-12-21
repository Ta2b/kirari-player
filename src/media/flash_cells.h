// The flash limiter's cells (media/flash_guard.h, media/flash_dimmer.h): the image as a grid of cells, each
// with its on-screen luminance in cd/m² and its share of saturated red.
//
// The pre-analysis (media/shot_measure.cpp) derives kFlashCellsW × kFlashCellsH of them from the points of
// the analysis grid (kernels/spec/frame_stats.h: 128 × 72, that is 8 × 8 points per cell), light averaged as
// light and not as code (an average code underestimates a half-white cell). The analysis at ingestion only
// has its sixteen zones (shot_cutter.h, zone_nits_of): 4 × 4 cells, without red.
//
// Saturated red: the working rule of WCAG 2.2 (criterion 2.3.1) and of EA IRIS (BSD-3), on the sRGB-encoded
// channels: a point with R / (R + G + B) ≥ 0.8 is worth (R − G − B) × 320, the others 0; a variation of 14
// counts (kFlashRedStep, 30 % under IRIS's 20). PQ and HLG points are first brought to the sRGB code they
// would have in SDR. The cell keeps the average of its points.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "kernels/spec/frame_stats.h"

namespace kirari::media {

inline constexpr int kFlashCellsW = 16;
inline constexpr int kFlashCellsH = 9;
inline constexpr std::size_t kFlashCellsMax = static_cast<std::size_t>(kFlashCellsW) * kFlashCellsH;
inline constexpr float kRedRatio = 0.8F;    // R / (R + G + B) of a saturated red
inline constexpr float kRedScale = 320.0F;  // (R − G − B) × 320, IRIS's scale

struct FlashCells {
  int w = 0;
  int h = 0;
  std::vector<float> nits;  // w × h, row by row: source luminance, in cd/m²
  std::vector<float> red;   // w × h, or empty: no red measurement
  bool empty() const {
    return w <= 0 || h <= 0 || nits.size() != static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
  }
  bool has_red() const { return !empty() && red.size() == nits.size(); }
};

// The share of saturated red of an sRGB-encoded point (R'G'B' from 0 to 1).
constexpr float red_saturation(float r, float g, float b) {
  const float sum = r + g + b;
  if (sum <= 0.0F || r < kRedRatio * sum) return 0.0F;
  const float red = (r - g - b) * kRedScale;
  return red > 0.0F ? red : 0.0F;
}

// The pre-analysis cells, from the points of the analysis grid in R'G'B' (three planes of frame_stats::kGridW
// × kGridH), transfer as the source's. SDR: IRIS's relative luminance times SDR white. PQ and HLG: apl_nits,
// the image's measured average luminance, to which the shape of the cells is brought back, as for the zones
// (zone_nits_of).
FlashCells flash_cells_of(std::span<const float> r, std::span<const float> g, std::span<const float> b,
                          kernels::FrameTransfer transfer, float apl_nits);

// Cells of any grid, all at the same luminance, without red (the tests).
FlashCells flat_cells(int w, int h, float nits);

}  // namespace kirari::media
