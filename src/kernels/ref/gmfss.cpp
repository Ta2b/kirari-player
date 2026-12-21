#include "kernels/ref/gmfss.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>

#include "kernels/ref/check.h"

namespace kirari::kernels::ref {
namespace {

// The splat: each source pixel's motion, sums and weights accumulated, then normalized.
std::vector<PlaneF> splat_core(const std::vector<PlaneF>& source, const SplatMotion& motion, float s) {
  const int w = source.front().width;
  const int h = source.front().height;
  std::vector<PlaneF> sums(source.size(), PlaneF(w, h));
  PlaneF weights(w, h);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const float fx = motion.planes[0].at(x, y);
      const float fy = motion.planes[1].at(x, y);
      const float z = motion.planes[2].at(x, y);
      // z clamped (NaN: the bottom of the interval, like fmaxf), destination in ]−1, size[.
      const float bounded_z = z > -kGmfssMetricLimit ? std::min(z, kGmfssMetricLimit) : -kGmfssMetricLimit;
      const float scale = std::exp(s * bounded_z);
      const float tx = static_cast<float>(x) + s * fx;
      const float ty = static_cast<float>(y) + s * fy;
      if (!(tx > -1.0F && tx < static_cast<float>(w) && ty > -1.0F && ty < static_cast<float>(h))) continue;
      const int x0 = static_cast<int>(std::floor(tx));
      const int y0 = static_cast<int>(std::floor(ty));
      const float east = tx - static_cast<float>(x0);
      const float west = static_cast<float>(x0 + 1) - tx;
      const float south = ty - static_cast<float>(y0);
      const float north = static_cast<float>(y0 + 1) - ty;
      const std::array corners{std::array{x0, y0}, std::array{x0 + 1, y0}, std::array{x0, y0 + 1},
                               std::array{x0 + 1, y0 + 1}};
      const std::array<float, 4> share{west * north, east * north, west * south, east * south};
      for (std::size_t k = 0; k < corners.size(); ++k) {
        const auto [cx, cy] = corners[k];
        if (cx < 0 || cx >= w || cy < 0 || cy >= h) continue;
        for (std::size_t c = 0; c < source.size(); ++c)
          sums[c].at(cx, cy) += source[c].at(x, y) * scale * share[k];
        weights.at(cx, cy) += scale * share[k];
      }
    }
  }
  for (PlaneF& p : sums) {
    for (std::size_t i = 0; i < p.data.size(); ++i) p.data[i] /= weights.data[i] + kGmfssNormalizeEpsilon;
  }
  return sums;
}

Result<void> check_source(const std::vector<PlaneF>& source, float s) {
  if (source.empty()) return fail(ErrorCode::SizeMismatch, "splat: no source plane");
  if (!(s >= 0.0F && s <= 1.0F)) {
    return fail(ErrorCode::ParameterOutOfRange, std::format("splat: instant {} outside [0, 1]", s));
  }
  for (const PlaneF& p : source) {
    if (auto ok = check_plane(p, "splat: source"); !ok) return ok;
    if (auto ok = check_same_size(source.front(), p, "splat: source"); !ok) return ok;
  }
  return {};
}

}  // namespace

Result<std::vector<PlaneF>> soft_splat(const std::vector<PlaneF>& source, const SplatMotion& motion,
                                       float s) {
  if (auto ok = check_source(source, s); !ok) return std::unexpected(ok.error());
  for (const PlaneF& p : motion.planes) {
    if (auto ok = check_plane(p, "splat: motion"); !ok) return std::unexpected(ok.error());
    if (auto ok = check_same_size(source.front(), p, "splat: motion"); !ok)
      return std::unexpected(ok.error());
  }
  return splat_core(source, motion, s);
}

}  // namespace kirari::kernels::ref
