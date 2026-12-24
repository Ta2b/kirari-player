// The linear layers around SPAN's blocks on values around a middle, for the bodies that sum their products in
// f16, by runs (Acc::kRuns) or by Winograd (pixel.cuh): f16 rounds in proportion to the sum, most of which is
// the level of the picture, the same at every pixel. So the colours lose kMiddle, and conv_cat's output,
// which to_pixel reads, what the network answers to a flat picture of that grey. The biases give both back:
// the outputs are the same numbers. Compiled by nvcc.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <numeric>
#include <utility>
#include <vector>

#include "gpu/nvidia/nets/span/joined.h"
#include "gpu/nvidia/nets/span/net.h"

namespace kirari::gpu::cuda::span_native {

inline constexpr float kMiddle = 0.5F;  // of the colours

inline float rounded(float v) {
  return __half2float(__float2half_rn(v));
}

// The bias of a layer that reads the image less kMiddle: conv_1, or conv_cat. image: its weights,
// [output][tap][value], which the kernels hold in f16.
inline std::vector<float> lifted(const float* bias, const std::vector<float>& image, int channels) {
  constexpr std::ptrdiff_t kInputs = std::ptrdiff_t{kImageTaps} * kImageValues;
  std::vector<float> to(static_cast<std::size_t>(channels));
  for (std::size_t o = 0; o < to.size(); ++o) {
    const auto row = image.begin() + static_cast<std::ptrdiff_t>(o) * kInputs;
    to[o] =
        static_cast<float>(std::accumulate(row, row + kInputs, static_cast<double>(bias[o]),
                                           [](double sum, float w) { return sum + kMiddle * rounded(w); }));
  }
  return to;
}

// conv_cat's output, a value per channel, for a picture whose colours are all at level: each tap of a
// convolution sees the same pixel.
inline std::vector<float> flat_answer(const SpanFp8Weights& weights, int channels, float level) {
  using Values = std::vector<float>;
  const auto layer = [channels](const SpanFp8ConvView& conv, const Values& x, int taps) {
    Values to(static_cast<std::size_t>(channels));
    const std::uint16_t* from = conv.weights;
    for (std::size_t o = 0; o < to.size(); ++o) {
      double sum = conv.bias[o];
      for (int t = 0; t < taps; ++t)
        for (const float v : x) sum += static_cast<double>(weight(*from++)) * v;
      to[o] = static_cast<float>(sum);
    }
    return to;
  };
  const auto relu = [](Values x) {
    for (float& v : x) v = std::max(v, 0.F);
    return x;
  };
  Values colours(kImageStored, 0.F);
  std::fill_n(colours.begin(), kImageValues, level);
  const Values first = layer(weights.first, colours, kImageTaps);
  Values x = first, early, hidden;
  for (int b = 0; b < weights.blocks; ++b) {
    const auto& conv = weights.conv[b];
    hidden = relu(layer(conv[0], x, 9));
    const Values v = layer(conv[2], relu(layer(conv[1], hidden, 9)), 9);
    const Values gate = layer(weights.attention[b], v, 1);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = (v[i] + x[i]) * std::tanh(gate[i]);
    if (b == 0) early = x;
  }
  Values sources;  // in the package's order
  for (const Values* const from :
       {&std::as_const(first), &std::as_const(x), &std::as_const(early), &std::as_const(hidden)})
    sources.insert(sources.end(), from->begin(), from->end());
  return layer(weights.concat, sources, 1);
}

struct Centred {
  std::vector<float> first, joined, pixel;  // the biases of conv_1, conv_cat and to_pixel
  std::vector<std::uint16_t> outside;       // halves: around conv_cat's output, in place of zeros
};

// image: image_weights.
inline Centred centre(const SpanFp8Weights& weights, const std::vector<float>& image, const Joined& joined,
                      int channels) {
  constexpr int kPixelOutputs = 48, kPixelTaps = 9;
  Centred to{.first = lifted(weights.first.bias, image, channels),
             .joined = lifted(joined.bias.data(), joined.image, channels),
             .pixel = {},
             .outside = {}};
  std::vector<float> offset = flat_answer(weights, channels, kMiddle);
  for (std::size_t i = 0; i < offset.size(); ++i) {
    offset[i] = rounded(offset[i]);
    // A network that overflows on grey: no offset.
    if (!std::isfinite(offset[i])) offset[i] = 0.F;
    to.joined[i] -= offset[i];
    to.outside.push_back(__half_as_ushort(__float2half_rn(-offset[i])));
  }
  const std::uint16_t* from = weights.pixel.weights;
  for (int o = 0; o < kPixelOutputs; ++o) {
    double bias = weights.pixel.bias[o];
    for (int t = 0; t < kPixelTaps; ++t)
      for (const float v : offset) bias += static_cast<double>(weight(*from++)) * v;
    to.pixel.push_back(static_cast<float>(bias));
  }
  return to;
}

}  // namespace kirari::gpu::cuda::span_native
