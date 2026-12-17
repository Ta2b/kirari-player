// Reference of the YUV ↔ RGB conversions, of the networks' preprocessing (planar float RGB) and of the
// postprocessing (YUV quantization, RGBA16 UNORM). Contract: spec/color.h and spec/resample.h. Tests:
// tests/unit/kernels/color_test.cpp.
#pragma once

#include <cstdint>
#include <vector>

#include "kernels/image.h"
#include "kernels/spec/resample.h"

namespace kirari::kernels::ref {

// Color description of a YUV image, already resolved (effective_matrix, effective_range, effective_siting).
struct ColorSpec {
  Matrix matrix = Matrix::Bt709;
  Range range = Range::Limited;
  Siting siting = Siting::Left;
};

// A conforming YUV image: dimensions within range (even in 4:2:0), chroma planes at the format's dimensions,
// each code ≤ max_code and, in P010, its 6 low bits zero.
Result<void> check_yuv(const YuvImage& image);

// Ingestion: YUV → planar float RGB, nominally [0, 1] and never clamped.
Result<RgbImage> yuv_to_rgb(const YuvImage& in, const ColorSpec& color, Filter chroma = kChainChromaFilter);

// Output: planar float RGB → quantized YUV of the format, without dithering by default. The chain passes
// kOutputSiting; RIFE passes kRifeSiting; the export through the CUDA sink, Bayer8 and the siting of its
// stream.
Result<YuvImage> rgb_to_yuv(const RgbImage& in, Format format, const ColorSpec& color,
                            Filter chroma = kChainChromaFilter, Dither dither = Dither::None);

// Ring output: interleaved RGBA16 UNORM, opaque alpha (unorm16).
Result<std::vector<std::uint16_t>> to_rgba16(const RgbImage& in);

}  // namespace kirari::kernels::ref
