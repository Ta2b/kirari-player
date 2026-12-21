// The flash limiter's cells (flash_cells.h): the light of the points averaged per cell. In SDR, the relative
// luminance of IRIS and WCAG (sRGB curve) times SDR white; in PQ and HLG, brought back to the image's
// measured average luminance.
#include "media/flash_cells.h"

#include <algorithm>
#include <cmath>

#include "kernels/ref/transfer.h"
#include "kernels/spec/transfer.h"

namespace kirari::media {
namespace {

// The light of an encoded channel. SDR: IRIS's sRGB curve (its sRGBValues table), as a share of white; under
// gamma 2.4, the dark grays of an anime flash lost a quarter of their difference and fell under the threshold
// (Re:Zero S4E18, 3:38: IRIS fails, kirari saw nothing). PQ and HLG: only the shape counts, the average is
// brought back to the APL.
float channel_light(float code, kernels::FrameTransfer transfer) {
  const float c = std::clamp(code, 0.0F, 1.0F);
  switch (transfer) {
    case kernels::FrameTransfer::Pq:
      return kernels::ref::pq_eotf(c);
    case kernels::FrameTransfer::Hlg:
      return std::pow(kernels::ref::hlg_inverse_oetf(c), 1.2F);  // OOTF at 1,000 cd/m², gamma 1.2
    case kernels::FrameTransfer::Sdr:
      break;
  }
  return kernels::ref::srgb_eotf(c);
}

// The saturated red of a point. SDR: on the encoded channels, like IRIS. PQ and HLG: the codes do not weigh
// the channels like an SDR code (the dark channels of a red come out relatively higher, and the ratio fell
// under 0.8 for a visible red), so the point is brought to the sRGB code it would have in SDR: BT.709
// primaries, relative to SDR white, out-of-gamut and above-white values clipped.
float red_of(float r, float g, float b, kernels::FrameTransfer transfer) {
  if (transfer == kernels::FrameTransfer::Sdr) return red_saturation(r, g, b);
  // The light of channel_light relative to SDR white: cd/m² in PQ, a share of the 1,000 cd/m² peak in HLG.
  const float scale =
      (transfer == kernels::FrameTransfer::Pq ? 1.0F : 1000.0F) / kernels::frame_stats::kSdrWhiteNits;
  const kernels::Rgb wide{.r = channel_light(r, transfer) * scale,
                          .g = channel_light(g, transfer) * scale,
                          .b = channel_light(b, transfer) * scale};
  const kernels::Rgb narrow = kernels::ref::convert_primaries(wide, kernels::kBt2020ToBt709);
  return red_saturation(kernels::ref::srgb_inverse_eotf(narrow.r), kernels::ref::srgb_inverse_eotf(narrow.g),
                        kernels::ref::srgb_inverse_eotf(narrow.b));
}

}  // namespace

FlashCells flash_cells_of(std::span<const float> r, std::span<const float> g, std::span<const float> b,
                          kernels::FrameTransfer transfer, float apl_nits) {
  namespace fs = kernels::frame_stats;
  constexpr std::size_t kPoints = static_cast<std::size_t>(fs::kGridW) * fs::kGridH;
  FlashCells cells;
  if (r.size() != kPoints || g.size() != kPoints || b.size() != kPoints) return cells;
  cells.w = kFlashCellsW;
  cells.h = kFlashCellsH;
  cells.nits.assign(kFlashCellsMax, 0.0F);
  cells.red.assign(kFlashCellsMax, 0.0F);
  std::vector<int> count(kFlashCellsMax, 0);
  // The luminance coefficients by primaries: BT.709 in SDR, BT.2020 in PQ and HLG.
  const bool wide = transfer != kernels::FrameTransfer::Sdr;
  const float kr = wide ? 0.2627F : 0.2126F;
  const float kg = wide ? 0.6780F : 0.7152F;
  const float kb = wide ? 0.0593F : 0.0722F;
  for (int gy = 0; gy < fs::kGridH; ++gy) {
    const int cy = gy * kFlashCellsH / fs::kGridH;
    for (int gx = 0; gx < fs::kGridW; ++gx) {
      const int cx = gx * kFlashCellsW / fs::kGridW;
      const std::size_t p = (static_cast<std::size_t>(gy) * fs::kGridW) + static_cast<std::size_t>(gx);
      const std::size_t c = (static_cast<std::size_t>(cy) * kFlashCellsW) + static_cast<std::size_t>(cx);
      cells.nits[c] += (kr * channel_light(r[p], transfer)) + (kg * channel_light(g[p], transfer)) +
                       (kb * channel_light(b[p], transfer));
      cells.red[c] += red_of(r[p], g[p], b[p], transfer);
      ++count[c];
    }
  }
  float sum = 0.0F;
  for (std::size_t c = 0; c < kFlashCellsMax; ++c) {
    const float n = static_cast<float>(std::max(count[c], 1));
    cells.nits[c] /= n;
    cells.red[c] /= n;
    sum += cells.nits[c];
  }
  if (!wide) {
    for (float& cell : cells.nits) cell *= kernels::frame_stats::kSdrWhiteNits;
    return cells;
  }
  const float mean = sum / static_cast<float>(kFlashCellsMax);
  for (float& cell : cells.nits) cell = mean > 0.0F ? apl_nits * cell / mean : apl_nits;
  return cells;
}

FlashCells flat_cells(int w, int h, float nits) {
  FlashCells cells;
  if (w <= 0 || h <= 0) return cells;
  cells.w = w;
  cells.h = h;
  cells.nits.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), nits);
  return cells;
}

}  // namespace kirari::media
