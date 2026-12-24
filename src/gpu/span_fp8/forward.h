// The SPAN of a ".span8" package computed in f32 on the CPU: a computation written separately from the
// kernels, against which the backend judges, at load time, what the native kernels return on the card
// (SpanFp8Engine, test at load time). It mostly serves the architectures where the kernels have never run in
// front of us (RTX 50: docs/cuda-kernels.md, native FP16 SPAN).
//
// The graph is that of AnimeJaNai's "unshuffle" SPAN (onnx_weights.h): 2×2 unshuffle (channel c·4 + dy·2 +
// dx), conv_1 (3×3), blocks (c1, Relu, c2, Relu, c3; output (x + c3)·tanh(att(c3))), concatenation of the
// output of conv_1, of the last block, of the first block and of the first Relu of the last block, conv_cat
// (1×1), to_pixel (3×3), DepthToSpace(4, CRD). Zero padding at the edge of each convolution, like the ONNX.
// The package's real channels (real_channels) only: the 16 padding channels of a b5f48 are zero.
//
// Slow (a plain loop): a few tens of thousands of input pixels, not a whole frame.
#pragma once

#include <span>
#include <vector>

#include "gpu/span_fp8/package.h"

namespace kirari::gpu::span_fp8 {

// The package's scales and FP8 flag are ignored: the FP16 weights as they are, computed in f32. rgb: 3 planes
// of height × width (even height and width), in [0, 1] in practice. Returns 3 planes of 2·height × 2·width;
// empty if the size does not fit (odd, zero, or rgb of the wrong length).
std::vector<float> forward(const Package& package, std::span<const float> rgb, int height, int width);

// Output pixels, from the top and the left, that a height × width crop of the frame computes like the whole
// frame: beyond that, the zero padding of the right and bottom edges of the crop makes itself felt. A 3×3
// convolution at the working half plane eats one row: conv_1, three per block, to_pixel.
int exact_side(int side, int blocks);

}  // namespace kirari::gpu::span_fp8
