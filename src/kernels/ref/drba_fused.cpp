#include "kernels/ref/drba_fused.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>

#include "kernels/ref/graph_ops.h"

namespace kirari::kernels::ref {
namespace {

using graph::Plane;

constexpr std::size_t kColours = 3;
constexpr std::size_t kEncodeChannels = kDrbaFusedEncodeChannels;

std::size_t area_of(int height, int width) {
  return static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
}

// The image warped with the middle one: the first one before the middle of the trio, the last one from there.
std::size_t side_of(const DrbaFusedState& s) {
  return s.instant < 0.5 ? 0 : 2;
}

// Channels first .. first + count - 1 of Z_k, the DepthToSpace of Y_k, times gain, enlarged by enlarge.
std::vector<Plane> enlarged_z(const DrbaFusedState& s, int k, int first, int count, int enlarge,
                              double gain) {
  const DrbaFusedDims y = drba_fused_y(k, s.height, s.width);
  const int h = 2 * y.height, w = 2 * y.width;
  std::vector<Plane> planes;
  for (int c = first; c < first + count; ++c) {
    const Plane z = graph::depth_to_space(s.y[static_cast<std::size_t>(k)], y.height, y.width, c);
    Plane& to = planes.emplace_back(graph::resize(z.data(), h, w, enlarge * h, enlarge * w));
    for (double& v : to) v *= gain;
  }
  return planes;
}

}  // namespace

std::vector<double> drba_fused_images(const DrbaFusedState& s, int reduce) {
  std::vector<double> out;
  for (std::size_t c = 0; c < static_cast<std::size_t>(kDrbaFusedImagePlanes); ++c)
    std::ranges::copy(graph::resize(s.images.data() + c * area_of(s.height, s.width), s.height, s.width,
                                    s.height / reduce, s.width / reduce),
                      std::back_inserter(out));
  return out;
}

std::vector<double> drba_fused_block_input(const DrbaFusedState& s, int k) {
  const DrbaFusedDims x = drba_fused_x(k, s.height, s.width);
  const std::size_t area = area_of(x.height, x.width);
  std::vector<double> out = drba_fused_images(s, drba_fused_reduce(k));
  out.reserve(static_cast<std::size_t>(x.elements()));
  const auto add = [&out](const Plane& plane) { out.insert(out.end(), plane.begin(), plane.end()); };
  const int eh = s.height / kDrbaFusedReduce, ew = s.width / kDrbaFusedReduce;
  for (std::size_t c = 0; c < static_cast<std::size_t>(kDrbaFusedEncodePlanes); ++c)
    add(graph::resize(s.encode.data() + c * area_of(eh, ew), eh, ew, x.height, x.width));
  const Plane tau(area, 2.0 * s.instant);
  if (k == 0) {
    add(tau);
    return out;
  }
  const std::vector<Plane> flow = enlarged_z(s, k - 1, 0, 4, 2, 2.0);
  const std::array<std::size_t, 2> warped{1, side_of(s)};
  // count planes of each of the two images, from the plane from of the input.
  const auto warp = [&](std::size_t from, std::size_t count) {
    for (std::size_t n = 0; n < warped.size(); ++n)
      for (std::size_t c = 0; c < count; ++c)
        add(graph::warp(out.data() + (from + warped[n] * count + c) * area, x.height, x.width, flow[2 * n],
                        flow[2 * n + 1]));
  };
  warp(0, kColours);
  warp(kDrbaFusedImagePlanes, kEncodeChannels);
  add(tau);
  for (const Plane& p : enlarged_z(s, k - 1, 4, 9, 2, 1.0)) add(p);  // the mask, the features
  for (const Plane& p : flow) add(p);
  return out;
}

DrbaFusedMotion drba_fused_motion(const DrbaFusedState& s) {
  constexpr int kLast = kDrbaFusedBlocks - 1;
  DrbaFusedMotion motion{.flow = {}, .mask = enlarged_z(s, kLast, 4, 1, kDrbaFusedReduce, 1.0)[0]};
  for (double& m : motion.mask) m = 1.0 / (1.0 + std::exp(-m));
  for (const Plane& p : enlarged_z(s, kLast, 0, 4, kDrbaFusedReduce, kDrbaFusedReduce))
    motion.flow.insert(motion.flow.end(), p.begin(), p.end());
  return motion;
}

std::vector<double> drba_fused_image(const DrbaFusedState& s, const DrbaFusedMotion& motion) {
  const std::size_t area = area_of(s.height, s.width);
  const auto warped = [&](std::size_t image, std::size_t colour, std::size_t n) {
    const auto flow = [&](std::size_t plane) {
      const auto from = motion.flow.begin() + static_cast<std::ptrdiff_t>(plane * area);
      return Plane(from, from + static_cast<std::ptrdiff_t>(area));
    };
    return graph::warp(s.images.data() + (image * kColours + colour) * area, s.height, s.width, flow(2 * n),
                       flow(2 * n + 1));
  };
  std::vector<double> image;
  for (std::size_t c = 0; c < kColours; ++c) {
    const Plane middle = warped(1, c, 0), side = warped(side_of(s), c, 1);
    for (std::size_t i = 0; i < area; ++i)
      image.push_back(middle[i] * motion.mask[i] + side[i] * (1.0 - motion.mask[i]));
  }
  return image;
}

}  // namespace kirari::kernels::ref
