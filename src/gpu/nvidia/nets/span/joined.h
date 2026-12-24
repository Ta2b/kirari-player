// The weights of the linear layers around SPAN's blocks, for the bodies that do not keep conv_1's output
// (nets/span/resident.cu, nets/span/turing.cu). conv_1 has no ReLU: its share of conv_cat is again a 3×3 of
// the image, whose weights and bias go through conv_cat's own. Compiled by nvcc.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/nets/span/net.h"

namespace kirari::gpu::cuda::span_native {

// Of the 3×3 of the image, [output][tap][value]: three planes of 2 × 2 halves, to which the package adds four
// zeros.
inline constexpr int kImageTaps = 9, kImageValues = 12, kImageStored = 16;

inline float weight(std::uint16_t v) {
  return __half2float(__ushort_as_half(v));
}

// conv_1.
inline std::vector<float> image_weights(const SpanFp8ConvView& first, int channels) {
  const int taps = channels * kImageTaps;
  std::vector<float> to(static_cast<std::size_t>(taps) * kImageValues);
  for (int i = 0; i < taps; ++i)
    for (int v = 0; v < kImageValues; ++v)
      to[static_cast<std::size_t>(i * kImageValues + v)] = weight(first.weights[i * kImageStored + v]);
  return to;
}

// conv_cat, its first source replaced by the image. tensors: [output][source][input], from the first block's
// output, the last one's, and the first ReLU of the last one.
struct Joined {
  std::vector<float> tensors, image, bias;
};
inline Joined join(const SpanFp8ConvView& cat, const SpanFp8ConvView& first, int channels) {
  // The package's sources: conv_1, the last block, the first one, the first ReLU of the last one.
  constexpr int kSources = 4, kFrom[]{2, 1, 3};
  const auto outputs = static_cast<std::size_t>(channels);
  Joined to{.tensors = std::vector<float>(outputs * 3 * outputs),
            .image = std::vector<float>(outputs * kImageTaps * kImageValues),
            .bias = std::vector<float>(outputs)};
  for (int o = 0; o < channels; ++o) {
    const std::uint16_t* const w = cat.weights + static_cast<std::size_t>(o) * kSources * outputs;
    for (int r = 0; r < 3; ++r)
      for (int i = 0; i < channels; ++i)
        to.tensors[static_cast<std::size_t>((o * 3 + r) * channels + i)] = weight(w[kFrom[r] * channels + i]);
    double bias = cat.bias[o];
    for (int i = 0; i < channels; ++i) bias += static_cast<double>(weight(w[i])) * first.bias[i];
    to.bias[static_cast<std::size_t>(o)] = static_cast<float>(bias);
    for (int t = 0; t < kImageTaps; ++t)
      for (int v = 0; v < kImageValues; ++v) {
        double sum = 0.;
        for (int i = 0; i < channels; ++i)
          sum += static_cast<double>(weight(w[i])) *
                 weight(first.weights[(i * kImageTaps + t) * kImageStored + v]);
        to.image[static_cast<std::size_t>((o * kImageTaps + t) * kImageValues + v)] = static_cast<float>(sum);
      }
  }
  return to;
}

}  // namespace kirari::gpu::cuda::span_native
