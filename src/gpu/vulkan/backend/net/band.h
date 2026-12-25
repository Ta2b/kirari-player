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
  std::uint32_t pixel = 0;  // 32-bit words from a pixel to the next
};

namespace detail {
// A tensor stored whole, in float16.
inline RowStore whole_rows(const Desc4& d) {
  return {.rows = d.h, .pixel = d.cp / 2};
}
}  // namespace detail

inline constexpr std::size_t kBandSources = 3;  // tensors that such a dispatch reads by rows, at most

struct BandPush {
  std::uint32_t from = 0;  // rows of the output
  std::uint32_t to = 0;
  RowStore output;
  std::array<RowStore, kBandSources> sources;

  std::vector<std::uint32_t> words() const {
    std::vector<std::uint32_t> out{from, to, 0, output.rows, output.place, output.pixel};
    for (const RowStore& s : sources) out.insert(out.end(), {s.rows, s.place, s.pixel});
    return out;
  }
};

// One that computes its whole output, as lowered.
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
};

}  // namespace kirari::gpu::vk::net
