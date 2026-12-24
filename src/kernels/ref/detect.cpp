// CPU reference of the pair measurement: scene-cut score and held-drawing blocks (contract: spec/detect.h).
#include "kernels/ref/detect.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <format>

#include "kernels/ref/check.h"

namespace kirari::kernels::ref {

Result<PairMeasure> pair_scores(const RgbImage& a, const RgbImage& b, float levels,
                                const RifeGeometry& geometry, float kr, float kb) {
  if (auto ok = check_same_size(a, b, "pair measurement"); !ok) return std::unexpected(ok.error());
  if (a.width() != b.width() || a.height() != b.height() || a.width() != geometry.width ||
      a.height() != geometry.height) {
    return fail(ErrorCode::SizeMismatch,
                std::format("frames {}x{} and {}x{} for a RIFE geometry {}x{}", a.width(), a.height(),
                            b.width(), b.height(), geometry.width, geometry.height));
  }
  if (!rife_fits(geometry.width, geometry.height, geometry.padded_width, geometry.padded_height)) {
    return fail(ErrorCode::ParameterOutOfRange,
                std::format("padded area outside multiples of {} or smaller than the frame", kRifeAlign));
  }
  if (!(levels > 0.0F)) return fail(ErrorCode::ParameterOutOfRange, "zero or negative luma levels");
  const float kg = 1.0F - kr - kb;
  const auto luma = [&](const RgbImage& image, int x, int y) {
    return kr * image.planes[0].at(x, y) + kg * image.planes[1].at(x, y) + kb * image.planes[2].at(x, y);
  };
  PairMeasure out;
  for (int y0 = 0; y0 < a.height(); y0 += kHeldBlock) {
    for (int x0 = 0; x0 < a.width(); x0 += kHeldBlock) {
      const int x1 = std::min(x0 + kHeldBlock, a.width());
      const int y1 = std::min(y0 + kHeldBlock, a.height());
      float sum = 0.0F;
      for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) sum += std::fabs(luma(a, x, y) - luma(b, x, y));
      }
      const float mean = sum / static_cast<float>((x1 - x0) * (y1 - y0));
      out.worst_block = std::max(out.worst_block, static_cast<std::uint32_t>(mean * levels * 256.0F));
      out.block_sums.push_back(static_cast<double>(sum));
      out.total += static_cast<double>(sum);
    }
  }
  const double area = static_cast<double>(a.width()) * static_cast<double>(a.height());
  out.scene_score = pair_scene_score(out.total, levels, area);
  return out;
}

}  // namespace kirari::kernels::ref
