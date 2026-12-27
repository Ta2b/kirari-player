#include "kernels/ref/gmfss_poses.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>

#include "kernels/ref/check.h"
#include "kernels/spec/poses.h"

namespace kirari::kernels::ref {
namespace {

float length_at(const SplatMotion& motion, int x, int y) {
  const float fx = motion.planes[0].at(x, y);
  const float fy = motion.planes[1].at(x, y);
  return std::sqrt(fx * fx + fy * fy);
}

// Clamped to [0, last]; NaN: 0, like fmaxf.
float on_plane(float at, int last) {
  return at > 0.0F ? std::min(at, static_cast<float>(last)) : 0.0F;
}

float bilinear(const PlaneF& plane, float x, float y) {
  const float cx = on_plane(x, plane.width - 1);
  const float cy = on_plane(y, plane.height - 1);
  const int x0 = static_cast<int>(cx);
  const int y0 = static_cast<int>(cy);
  const int x1 = std::min(x0 + 1, plane.width - 1);
  const int y1 = std::min(y0 + 1, plane.height - 1);
  const float ax = cx - static_cast<float>(x0);
  const float ay = cy - static_cast<float>(y0);
  const float top = plane.at(x0, y0) * (1.0F - ax) + plane.at(x1, y0) * ax;
  const float bottom = plane.at(x0, y1) * (1.0F - ax) + plane.at(x1, y1) * ax;
  return top * (1.0F - ay) + bottom * ay;
}

Result<void> check_motion(const SplatMotion& motion, const PlaneF& like) {
  for (const PlaneF& p : motion.planes) {
    if (auto ok = check_plane(p, "GMFSS poses: motion"); !ok) return ok;
    if (auto ok = check_same_size(like, p, "GMFSS poses: motion"); !ok) return ok;
  }
  return {};
}

// How many points of the ratios a point of the motion covers along an axis: 1, 2 or 4; 0: another size.
int covered(const PlaneF& ratios, const PlaneF& motion) {
  for (const int side : {1, 2, 4})
    if (ratios.width == side * motion.width && ratios.height == side * motion.height) return side;
  return 0;
}

float mean_over(const PlaneF& ratios, int x, int y, int side) {
  float sum = 0.0F;
  for (int j = 0; j < side; ++j)
    for (int i = 0; i < side; ++i) sum += ratios.at(side * x + i, side * y + j);
  return sum / static_cast<float>(side * side);
}

float bounded_metric(float z) {
  return z > -kGmfssMetricLimit ? std::min(z, kGmfssMetricLimit) : -kGmfssMetricLimit;
}

}  // namespace

Result<GmfssRatios> gmfss_pose_ratios(const SplatMotion* before, const SplatMotion& from_a,
                                      const SplatMotion& from_b) {
  const PlaneF& like = from_a.planes[0];
  for (const SplatMotion* motion : {&from_a, &from_b, before}) {
    if (motion == nullptr) continue;
    if (auto ok = check_motion(*motion, like); !ok) return std::unexpected(ok.error());
  }
  GmfssRatios ratios{PlaneF(like.width, like.height), PlaneF(like.width, like.height)};
  for (int y = 0; y < like.height; ++y) {
    for (int x = 0; x < like.width; ++x) {
      const float moved = before != nullptr ? length_at(*before, x, y) : 0.0F;
      ratios[0].at(x, y) = pose_ratio(moved, length_at(from_a, x, y));
    }
  }
  for (int y = 0; y < like.height; ++y) {
    for (int x = 0; x < like.width; ++x) {
      ratios[1].at(x, y) = bilinear(ratios[0], static_cast<float>(x) + from_b.planes[0].at(x, y),
                                    static_cast<float>(y) + from_b.planes[1].at(x, y));
    }
  }
  return ratios;
}

Result<SplatMotion> gmfss_pose_motion(const GmfssRatios& ratios, const SplatMotion& motion, int side,
                                      float t) {
  if (side != 0 && side != 1)
    return fail(ErrorCode::ParameterOutOfRange, std::format("GMFSS poses: side {}", side));
  if (!(t > 0.0F && t < 1.0F))
    return fail(ErrorCode::ParameterOutOfRange, std::format("GMFSS poses: instant {} outside ]0, 1[", t));
  if (auto ok = check_motion(motion, motion.planes[0]); !ok) return std::unexpected(ok.error());
  const PlaneF& own = ratios[static_cast<std::size_t>(side)];
  if (auto ok = check_plane(own, "GMFSS poses: ratios"); !ok) return std::unexpected(ok.error());
  const int square = covered(own, motion.planes[0]);
  if (square == 0) return fail(ErrorCode::SizeMismatch, "GMFSS poses: a motion of another level");
  const GmfssPoseScale scale = gmfss_pose_scale(side, t);
  SplatMotion out = motion;
  for (int y = 0; y < motion.planes[0].height; ++y) {
    for (int x = 0; x < motion.planes[0].width; ++x) {
      const float by = scale.offset + scale.gain * mean_over(own, x, y, square);
      out.planes[0].at(x, y) *= by;
      out.planes[1].at(x, y) *= by;
      out.planes[2].at(x, y) = bounded_metric(motion.planes[2].at(x, y)) * by;
    }
  }
  return out;
}

}  // namespace kirari::kernels::ref
