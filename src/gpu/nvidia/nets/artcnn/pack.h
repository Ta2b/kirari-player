// The weights of ArtCNN as its kernel keeps them (nets/artcnn/stream.cuh): the linear layers folded two by
// two, the 3×3 at the points of Winograd's transforms, the last layer at those of a product of polynomials,
// in halves and in the order of the lanes. On the processor, in f64.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/kernels/conv/layer.h"

namespace kirari::gpu::cuda::artcnn {

// Two layers in one, `outer` after `inner`: 5×5 taps [out][5][5][in] and a bias.
struct Fold {
  int in = 0, out = 0;
  std::vector<double> taps, bias;

  double tap(int o, int row, int column, int i) const {
    if (column < 0 || column > 4) return 0.;
    return taps[static_cast<std::size_t>(((o * 5 + row) * 5 + column) * in + i)];
  }
};
// row, column: 0 for all the taps of `outer`; 1 or 2 for those that look outside the image from a pixel of
// its first or last row or column, where the middle tensor is zero: what a border takes away.
Fold fold(const RifeNativeConv& inner, const RifeNativeConv& outer, int row = 0, int column = 0);

// Params::weights, four words by four. conv: the seven layers of the network, the first one from the luma.
// Shape: nets/artcnn/stream.h.
template <class S>
std::vector<std::uint32_t> pack(const std::array<RifeNativeConv, 7>& conv, int width);

}  // namespace kirari::gpu::cuda::artcnn
