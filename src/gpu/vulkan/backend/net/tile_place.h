// The place of a value in a 16 × 16 tile of weights, by rows or by columns.
#pragma once

#include <cstddef>

namespace kirari::gpu::vk::net {

constexpr std::size_t tile_place(std::size_t row, std::size_t column, bool by_column) {
  return by_column ? (column * 16) + row : (row * 16) + column;
}

}  // namespace kirari::gpu::vk::net
