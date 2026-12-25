// How the lanes of a subgroup of 32 share the matrices of 16 × 16 weights that a kernel keeps in their
// registers (shaders/net_matrix_lanes.glsl), for those that store such weights (net/conv_relay.h,
// net/conv_ends.h).
#pragma once

#include <cstdint>
#include <vector>

#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/program.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::uint32_t kLanes = 32;  // of a subgroup
inline constexpr std::uint32_t kMatrixSide = 16;

// A weight that a lane holds. The sixteen inputs of a cell come from four lanes, four neighbours from each:
// this weight multiplies the input `four` of the lane that has the same rank as this one modulo 4, `share`.
struct LaneWeight {
  std::uint32_t output = 0;  // row of the matrix
  std::uint32_t share = 0;
  std::uint32_t four = 0;
};

// Adds a matrix to those of out, in the order of the registers of its lanes (LANE_HOLD), sixteen bytes a lane
// once in float16: value gives each weight.
template <class Value>
void add_lane_matrix(std::vector<float>& out, Value value) {
  constexpr std::uint32_t kHeld = 8;  // of a matrix, by a lane
  for (std::uint32_t lane = 0; lane < kLanes; ++lane)
    for (std::uint32_t s = 0; s < kHeld; ++s)
      out.push_back(
          static_cast<float>(value(LaneWeight{.output = (lane / 4) + (s / 2 % 2 * (kMatrixSide / 2)),
                                              .share = lane % 4,
                                              .four = (s / 4 * 2) + (s % 2)})));
}

// The form of these kernels on a device: on one without matrices, their products written out.
inline MatrixForm lane_form(const Target& target) {
  return target.matrix_units ? matrix_form(target) : MatrixForm::Emulated;
}

}  // namespace kirari::gpu::vk::net::detail
