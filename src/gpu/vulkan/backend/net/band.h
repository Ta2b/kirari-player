// A dispatch that computes some rows of its output: its push block (shaders/net_band.glsl), and what the
// lowering keeps of it so that a chain of them may run in waves (net/waves.h, net/wave_program.h).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/vulkan/backend/net/params.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// Where a tensor keeps its rows: row y at (y + place) modulo rows. Whole: the rows of the image, and place 0.
struct RowStore {
  std::uint32_t rows = 1;
  std::uint32_t place = 0;
  std::uint32_t row = 0;    // 32-bit words from a row to the next
  std::uint32_t pixel = 0;  // from a pixel to the next
  std::uint32_t first = 0;  // before the first value
};

namespace detail {
// A tensor stored whole, in float16, from this channel on.
inline RowStore whole_rows(const Desc4& d, std::uint32_t channel = 0) {
  return {.rows = d.h, .row = d.w * (d.cp / 2), .pixel = d.cp / 2, .first = channel / 2};
}
}  // namespace detail

inline constexpr std::size_t kBandSources = 3;  // tensors that such a dispatch reads by rows, at most

struct BandPush {
  std::uint32_t from = 0;  // rows of the output
  std::uint32_t to = 0;
  std::uint32_t width = 0;  // of the image
  std::uint32_t height = 0;
  // Of net_conv_relay.comp, each a float16 twice: k of the LeakyRelus of its inputs and of its outputs, and
  // what multiplies the residual.
  std::uint32_t in_slope = 0;
  std::uint32_t out_slope = 0;
  std::uint32_t scale = 0;
  // The slices of its outputs that the groups share, and those of a pixel: the next ones go to the pixel on
  // the right, then to the two below (a DepthToSpace of 2).
  std::uint32_t slices = 1;
  std::uint32_t side_by_side = 1;
  RowStore output;
  std::array<RowStore, kBandSources> sources;

  std::vector<std::uint32_t> words() const {
    std::vector<std::uint32_t> out{from,     to,        0,     width,  height,
                                   in_slope, out_slope, scale, slices, side_by_side};
    const auto add = [&](const RowStore& s) {
      out.insert(out.end(), {s.rows, s.place, s.row, s.pixel, s.first});
    };
    add(output);
    for (const RowStore& s : sources) add(s);
    return out;
  }
};

// The cycles of a unit on a tile of 16 × 4 pixels, for so many products of channels per pixel: in float16,
// its matrix units make 512 of them per cycle, of which these kernels reach two thirds.
constexpr double tile_cycles(std::uint32_t products) {
  return 64.0 * products * 1.5 / 512.0;
}

// One that computes its whole output, as lowered. Several of the same node, one after the other: each adds to
// what the one before has left in the output.
struct BandDispatch {
  // Its tensors, and their rank among its bindings.
  struct Side {
    lower::TensorId tensor = lower::kNoTensor;  // kNoTensor: it has none
    std::uint32_t binding = 0;
    // Of a source: the rows read above and below a row of the output, and whether the output may take the
    // place of this tensor, which the constant in_place_constant then says.
    std::uint32_t radius = 0;
    bool in_place = false;
  };
  std::size_t dispatch = 0;  // rank in the program
  BandPush push;
  std::array<Side, kBandSources> sources;
  Side output;
  std::uint32_t in_place_constant = 0;
  std::uint32_t height = 0;
  std::uint32_t row_bytes = 0;  // of its output stored alone; 0: it is always stored whole
  // The tiles of 16 × 4 pixels that four of its rows have, for the units to share, and the cycles on each.
  std::uint32_t tiles = 0;
  double cycles = 0.0;
};

}  // namespace kirari::gpu::vk::net
