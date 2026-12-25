// A dispatch that computes some rows of its output: its push block (shaders/net_band.glsl), and what the
// lowering keeps of it so that a chain of them may run in waves (net/waves.h, net/wave_program.h).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// Where a tensor keeps its rows: row y at (y + place) modulo rows. Whole: the rows of the image, and place 0.
struct RowStore {
  std::uint32_t rows = 1;
  std::uint32_t place = 0;
};

struct BandPush {
  std::uint32_t from = 0;  // rows of the output
  std::uint32_t to = 0;
  RowStore source;
  RowStore residual;
  RowStore output;
  std::uint32_t source_pixel = 0;  // 32-bit words from a pixel to the next
  std::uint32_t residual_pixel = 0;
  std::uint32_t output_pixel = 0;

  std::vector<std::uint32_t> words() const {
    return {from,        to,           source.rows,  source.place,   residual.rows, residual.place,
            output.rows, output.place, source_pixel, residual_pixel, output_pixel,  0};
  }
};

// One that computes its whole output, as lowered.
struct BandDispatch {
  // Its tensors, and their rank among its bindings.
  struct Side {
    lower::TensorId tensor = lower::kNoTensor;  // kNoTensor: it has none
    std::uint32_t binding = 0;
  };
  std::size_t dispatch = 0;  // rank in the program
  BandPush push;
  Side source;
  Side residual;
  Side output;
  std::uint32_t radius = 0;  // rows of the source read above and below a row of the output
  // The constant that says that the residual and the output are the same rows; without a residual, of no use.
  std::uint32_t in_place_constant = 0;
  std::uint32_t height = 0;
  std::uint32_t row_bytes = 0;  // of a tensor stored alone, the same for the three
};

}  // namespace kirari::gpu::vk::net
