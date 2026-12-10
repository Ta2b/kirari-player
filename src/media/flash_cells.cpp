// Les cases du limiteur de flashs (flash_cells.h) : la lumière des points moyennée par case. En SDR, la
// luminance relative d'IRIS et de WCAG (courbe sRGB) fois le blanc SDR ; en PQ et HLG, ramenée à la luminance
// moyenne mesurée de l'image.
#include "media/flash_cells.h"

#include <algorithm>
#include <cmath>

#include "kernels/ref/transfer.h"

namespace kirari::media {
namespace {

// La lumière d'un canal encodé. SDR : la courbe sRGB d'IRIS (sa table sRGBValues), en part du blanc ; sous
// γ 2,4, les gris sombres d'un flash d'anime perdaient un quart de leur écart et passaient sous le seuil
// (Re:Zero S4E18, 3:38 : IRIS échoue, kirari ne voyait rien). PQ et HLG : seule la forme compte, la moyenne
// est ramenée à l'APL.
float channel_light(float code, kernels::FrameTransfer transfer) {
  const float c = std::clamp(code, 0.0F, 1.0F);
  switch (transfer) {
    case kernels::FrameTransfer::Pq:
      return kernels::ref::pq_eotf(c);
    case kernels::FrameTransfer::Hlg:
      return std::pow(kernels::ref::hlg_inverse_oetf(c), 1.2F);  // OOTF à 1 000 cd/m², gamma 1,2
    case kernels::FrameTransfer::Sdr:
      break;
  }
  return c <= 0.04045F ? c / 12.92F : std::pow((c + 0.055F) / 1.055F, 2.4F);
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
  // Les coefficients de la luminance selon les primaires : BT.709 en SDR, BT.2020 en PQ et HLG.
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
      cells.red[c] += red_saturation(r[p], g[p], b[p]);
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
