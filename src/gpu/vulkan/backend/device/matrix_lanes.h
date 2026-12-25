// How NVIDIA's driver spreads a cooperative matrix over the 32 lanes of a subgroup: PTX's mapping of the
// operands of mma.sync, the same on Turing and on Ada. Weights stored in the order of the lanes are read by
// each lane in one line of sixteen bytes, where coopMatLoad reads a storage buffer value by value. Vulkan
// promises nothing of it: a kernel that counts on it is compared with another one on the card first.
#pragma once

#include <cstddef>

namespace kirari::gpu::vk {

inline constexpr std::size_t kMatrixLanes = 32;
inline constexpr std::size_t kLaneHalves = 8;  // of a 16 × 16 matrix of float16, by lane

struct MatrixPlace {
  std::size_t row = 0;
  std::size_t column = 0;
};
// The place, in a 16 × 16 matrix of use B, of the element e of a lane; in a matrix of use A and in the sums,
// the same with the row and the column exchanged.
constexpr MatrixPlace place_in_b(std::size_t lane, std::size_t e) {
  return {.row = 2 * (lane % 4) + (e & 1U) + 8 * ((e >> 1U) & 1U), .column = lane / 4 + 8 * (e >> 2U)};
}

// The channel, among sixteen, to put in a column of the inputs or of the sums for a lane to have four in a
// row, which a kernel then reads and writes at once.
constexpr std::size_t channel_in_row(std::size_t column) {
  return (column % 8 / 2 * 4) + (column & 1U) + (column / 8 * 2);
}

}  // namespace kirari::gpu::vk
