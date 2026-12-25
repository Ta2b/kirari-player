// One Conv under test, between a 1 × 1 that makes its input and what follows it (its epilogue), as a lower
// graph: shared by the tests of the Conv variants.
#pragma once

#include <cstddef>
#include <cstdint>

#include "lower/graph.h"

namespace kirari::gpu::vk::test {

// What follows the Conv under test. Output: nothing, its result is the graph's (Nchw). The others are read by
// a 1 × 1 (Nhwc16), the DepthToSpace only with Layer::space_read, Plain without activation. Same: its input
// is its residual, as in RIFE's ResConv. Gate: its own epilogue is a gate; Block: SPAN's end of block, the
// gate of a 1 × 1 that reads its result; BlockCat: the same, whose output and residual are written in place
// in a channel Concat, at its pixel stride.
enum class End : std::uint8_t {
  Output,
  Relu,
  Residual,
  Same,
  PRelu,
  Gate,
  SpaceDcr,
  SpaceCrd,
  Plain,
  Leaky,
  Block,
  BlockCat
};

struct Layer {
  std::int64_t cin = 0;
  std::int64_t cout = 0;
  std::int64_t kh = 3;
  std::int64_t kw = 3;
  End end = End::Relu;
  std::int64_t n = 1;
  std::int64_t h = 11;
  std::int64_t w = 17;
  std::int64_t stride = 1;
  std::int64_t dilation = 1;
  // Its input goes through a LeakyRelu that it applies itself (lower::ConvAttrs::in_slope): the raw values,
  // which are also the residual of Same, have another reader.
  bool leaky_input = false;
  bool space_read = false;  // a 1 × 1 reads the output of the DepthToSpace
};

// The channels of the graph's input x, [n, kLayerInputs, h, w] in float16.
inline constexpr std::int64_t kLayerInputs = 8;

// x → 1 × 1 + Relu (Nhwc16) → the Conv under test, then its end.
kirari::lower::Graph conv_layer(const Layer& layer);

// The Conv under test in this graph.
std::size_t tested_node(const kirari::lower::Graph& graph);

}  // namespace kirari::gpu::vk::test
