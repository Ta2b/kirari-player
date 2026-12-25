// The weights of ArtCNN as its kernel keeps them (nets/artcnn/stream.cuh): the linear layers folded two by
// two, the 3×3 at the points of Winograd's transforms, the last layer at those of a product of polynomials
// (onnx/artcnn_fold.h), in halves and in the order of the lanes. On the processor, in f64.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/kernels/conv/layer.h"

namespace kirari::gpu::cuda::artcnn {

// Params::weights, four words by four. conv: the seven layers of the network, the first one from the luma.
// Shape: nets/artcnn/stream.h.
template <class S>
std::vector<std::uint32_t> pack(const std::array<RifeNativeConv, 7>& conv, int width);

}  // namespace kirari::gpu::cuda::artcnn
