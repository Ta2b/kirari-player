#include "kernels/ref/gmfss_ifnet.h"

#include <cmath>
#include <cstddef>
#include <utility>

namespace kirari::kernels::ref {
namespace {

std::size_t area(const GmfssIfnetState& state) {
  return static_cast<std::size_t>(state.height) * static_cast<std::size_t>(state.width);
}

// The three planes of an image, moved by its flow.
std::array<graph::Plane, 3> moved(const GmfssIfnetState& state, std::size_t image) {
  std::array<graph::Plane, 3> out;
  for (std::size_t c = 0; c < out.size(); ++c)
    out[c] = graph::warp(state.images[image].data() + (c * area(state)), state.height, state.width,
                         state.motion[2 * image], state.motion[(2 * image) + 1]);
  return out;
}

}  // namespace

GmfssIfnetState gmfss_ifnet_start(int height, int width, std::array<std::vector<double>, 2> images,
                                  double time) {
  GmfssIfnetState state{
      .height = height, .width = width, .images = std::move(images), .time = time, .motion = {}};
  state.motion.fill(graph::Plane(area(state), 0.0));
  return state;
}

std::vector<double> gmfss_ifnet_input(const GmfssIfnetState& state, int block) {
  std::vector<graph::Plane> planes;
  for (std::size_t image = 0; image < 2; ++image)
    for (graph::Plane& plane : moved(state, image)) planes.push_back(std::move(plane));
  planes.emplace_back(area(state), state.time);
  const int reduce = gmfss_ifnet_reduce(block);
  if (block > 0) {
    planes.push_back(state.motion[4]);
    for (std::size_t c = 0; c < 4; ++c)
      for (double& flow : planes.emplace_back(state.motion[c])) flow /= reduce;
  }
  std::vector<double> x;
  for (const graph::Plane& plane : planes) {
    const graph::Plane reduced =
        graph::resize(plane.data(), state.height, state.width, state.height / reduce, state.width / reduce);
    x.insert(x.end(), reduced.begin(), reduced.end());
  }
  return x;
}

void gmfss_ifnet_find(GmfssIfnetState& state, int block, std::span<const double> y) {
  const int reduce = gmfss_ifnet_reduce(block);
  const int height = state.height / reduce, width = state.width / reduce;
  for (std::size_t c = 0; c < state.motion.size(); ++c) {
    const graph::Plane found = graph::depth_to_space(y, height / 2, width / 2, static_cast<int>(c));
    const graph::Plane whole = graph::resize(found.data(), height, width, state.height, state.width);
    const double length = c < 4 ? reduce : 1.0;  // the flows are in pixels of the block's input
    for (std::size_t i = 0; i < whole.size(); ++i) state.motion[c][i] += length * whole[i];
  }
}

std::vector<double> gmfss_ifnet_image(const GmfssIfnetState& state) {
  const auto a = moved(state, 0), b = moved(state, 1);
  std::vector<double> out;
  out.reserve(a.size() * area(state));
  for (std::size_t c = 0; c < a.size(); ++c) {
    for (std::size_t i = 0; i < area(state); ++i) {
      const double share = 1.0 / (1.0 + std::exp(-state.motion[4][i]));
      out.push_back(a[c][i] * share + b[c][i] * (1.0 - share));
    }
  }
  return out;
}

}  // namespace kirari::kernels::ref
