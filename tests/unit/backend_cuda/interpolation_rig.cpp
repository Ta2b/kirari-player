#include "interpolation_rig.h"

#include <algorithm>
#include <cmath>

#include "../../support/worse.h"
#include "gpu/nvidia/kernels/texel.h"
#include "kernels/ref/half.h"

namespace kirari::test {
namespace {

std::size_t points(int height, int width) {
  return static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
}

// The output of a block as the ones after it read it, four texels to a pixel: the channel
// 4c + 2 (row & 1) + (column & 1) of the pixel is the channel c of the texel.
Values as_texels(const Values& y) {
  Values z(2 * y.height, 2 * y.width, y.channels / 4);
  for (int row = 0; row < z.height; ++row)
    for (int column = 0; column < z.width; ++column)
      for (int c = 0; c < z.channels; ++c)
        z.at(row, column, c) = y.at(row / 2, column / 2, 4 * c + 2 * (row & 1) + (column & 1));
  return z;
}
Values channels_of(const Values& from, int first, int count) {
  Values out(from.height, from.width, count);
  for (std::size_t i = 0; i < out.v.size(); ++i) {
    const std::size_t pixel = i / static_cast<std::size_t>(count), c = i % static_cast<std::size_t>(count);
    out.v[i] = from.v[pixel * static_cast<std::size_t>(from.channels) + static_cast<std::size_t>(first) + c];
  }
  return out;
}

// The texel of each point, in rows of the card.
template <class Texel>
void send_texels(std::uint32_t* device, int height, int width, Texel texel) {
  const auto row = static_cast<std::size_t>(gpu::cuda::texel_row(width));
  std::vector<std::uint32_t> texels(static_cast<std::size_t>(height) * row);
  for (std::size_t i = 0; i < points(height, width); ++i)
    texels[i / static_cast<std::size_t>(width) * row + i % static_cast<std::size_t>(width)] = texel(i);
  send(device, texels);
}
std::vector<std::uint32_t> read_texels(const std::uint32_t* device, int height, int width) {
  const auto row = static_cast<std::size_t>(gpu::cuda::texel_row(width));
  const auto rows = read<std::uint32_t>(device, static_cast<std::size_t>(height) * row);
  std::vector<std::uint32_t> texels(points(height, width));
  for (std::size_t i = 0; i < texels.size(); ++i)
    texels[i] = rows[i / static_cast<std::size_t>(width) * row + i % static_cast<std::size_t>(width)];
  return texels;
}

}  // namespace

// --- Memory of the card ---

double as_half(double v) {
  return static_cast<double>(kernels::ref::round_to_half(static_cast<float>(v)));
}
void upload_half(void* device, const std::vector<double>& values) {
  std::vector<std::uint16_t> half(values.size());
  std::ranges::transform(values, half.begin(),
                         [](double v) { return kernels::ref::float_to_half(static_cast<float>(v)); });
  send(device, half);
}
std::vector<double> download_half(const void* device, std::size_t count) {
  const std::vector<std::uint16_t> half = read<std::uint16_t>(device, count);
  std::vector<double> out(count);
  std::ranges::transform(half, out.begin(),
                         [](std::uint16_t v) { return static_cast<double>(kernels::ref::half_to_float(v)); });
  return out;
}

void send_colours(std::uint32_t* device, std::span<const double> planes, int height, int width) {
  send_texels(device, height, width, [&](std::size_t i) {
    std::uint32_t texel = 3U << 30U;
    for (std::size_t c = 0; c < 3; ++c)
      texel |= static_cast<std::uint32_t>(std::lround(planes[c * points(height, width) + i] * 1023.0))
               << (10U * c);
    return texel;
  });
}
void send_pair(std::uint32_t* device, std::span<const double> planes, int height, int width) {
  const auto half = [&](std::size_t i) {
    return static_cast<std::uint32_t>(kernels::ref::float_to_half(static_cast<float>(planes[i])));
  };
  send_texels(device, height, width,
              [&](std::size_t i) { return half(i) | half(points(height, width) + i) << 16U; });
}
std::vector<double> read_pair(const std::uint32_t* device, int height, int width) {
  const std::vector<std::uint32_t> texels = read_texels(device, height, width);
  std::vector<double> planes(2 * texels.size());
  for (std::size_t i = 0; i < planes.size(); ++i) {
    const std::uint32_t texel = texels[i % texels.size()];
    planes[i] = static_cast<double>(kernels::ref::half_to_float(
        static_cast<std::uint16_t>(i < texels.size() ? texel & 0xffffU : texel >> 16U)));
  }
  return planes;
}
double colours_apart(const std::uint32_t* device, std::span<const double> planes, int height, int width) {
  const std::vector<std::uint32_t> texels = read_texels(device, height, width);
  double apart = 0.0;
  for (std::size_t i = 0; i < 3 * texels.size(); ++i) {
    const std::uint32_t level = texels[i % texels.size()] >> (10U * (i / texels.size())) & 1023U;
    apart = worse(apart, std::abs(static_cast<double>(level) - std::clamp(planes[i], 0., 1.) * 1023.));
  }
  return apart;
}

// --- Tensors and layers ---

Values by_pixels(const std::vector<double>& planes, int height, int width, int channels) {
  Values out(height, width, channels);
  std::size_t from = 0;
  for (int c = 0; c < channels; ++c)
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) out.at(y, x, c) = planes[from++];
  return out;
}
std::vector<double> by_planes(const Values& values) {
  std::vector<double> out;
  out.reserve(values.v.size());
  for (int c = 0; c < values.channels; ++c)
    for (int y = 0; y < values.height; ++y)
      for (int x = 0; x < values.width; ++x) out.push_back(values.at(y, x, c));
  return out;
}

double psnr_of(const std::vector<double>& got, const std::vector<double>& want) {
  REQUIRE(got.size() == want.size());
  double square = 0.0;
  double peak = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    square += (got[i] - want[i]) * (got[i] - want[i]);
    peak = std::max(peak, std::abs(want[i]));
  }
  return square == 0.0 ? 200.0 : 10.0 * std::log10(peak * peak * static_cast<double>(got.size()) / square);
}

gpu::cuda::RifeNativeConv native(const onnx::GmfssGridConv& conv) {
  gpu::cuda::RifeNativeConv out{.transposed = conv.transposed,
                                .cin = conv.cin,
                                .cout = conv.cout,
                                .stride = conv.stride,
                                .weights = conv.weights,
                                .depth = {},
                                .bias = conv.bias,
                                .slope = {},
                                .scale = {}};
  if (conv.out_slope != 1.F) out.slope.assign(static_cast<std::size_t>(conv.cout), conv.out_slope);
  return out;
}

gpu::cuda::RifeNativeConv residual_layer(Draw& draw, int channels, Residual kind) {
  const auto count = static_cast<std::size_t>(channels);
  gpu::cuda::RifeNativeConv layer;
  if (kind == Residual::kDense) {
    layer = native(draw.conv(channels, channels));
  } else {
    const auto reach = [](int terms) { return std::sqrt(3.F / static_cast<float>(terms)); };
    layer.cin = layer.cout = channels;
    layer.weights = draw.numbers(count * count, reach(channels));
    layer.depth = draw.numbers(9 * count, reach(9));
    layer.bias = draw.numbers(count, .25F);
  }
  layer.slope.assign(count, kSlope);
  layer.scale = draw.numbers(count, 1.F);
  return layer;
}

Values replayed(const gpu::cuda::RifeNativeConv& layer, const Values& in) {
  onnx::GmfssGridConv conv{.transposed = layer.transposed,
                           .cin = layer.cin,
                           .cout = layer.cout,
                           .stride = layer.stride,
                           .weights = layer.weights,
                           .bias = layer.bias,
                           .out_slope = layer.slope.empty() ? 1.F : layer.slope.front()};
  const auto inputs = static_cast<std::size_t>(layer.cin);
  if (!layer.depth.empty()) {
    conv.weights.resize(9 * layer.weights.size());
    for (std::size_t i = 0; i < conv.weights.size(); ++i) {
      const std::size_t input = i % inputs, tap = i / inputs % 9, output = i / inputs / 9;
      conv.weights[i] = layer.weights[output * inputs + input] * layer.depth[input * 9 + tap];
    }
  }
  if (layer.scale.empty()) return convolved(conv, in, nullptr);
  const std::size_t each = conv.weights.size() / layer.scale.size();
  for (std::size_t i = 0; i < conv.weights.size(); ++i) conv.weights[i] *= layer.scale[i / each];
  for (std::size_t i = 0; i < conv.bias.size(); ++i) conv.bias[i] *= layer.scale[i];
  return convolved(conv, in, &in);
}

onnx::GmfssGridConv first_conv(Draw& draw, const Values& in, int outputs, int stride) {
  onnx::GmfssGridConv conv = draw.conv(in.channels, outputs, stride, false, 1.F, kSlope);
  std::vector<double> energy(static_cast<std::size_t>(in.channels), 1e-12);
  for (std::size_t i = 0; i < in.v.size(); ++i) energy[i % energy.size()] += in.v[i] * in.v[i];
  for (std::size_t i = 0; i < conv.weights.size(); ++i)
    conv.weights[i] *=
        static_cast<float>(.5 / std::sqrt(energy[i % energy.size()] * static_cast<double>(energy.size()) /
                                          static_cast<double>(in.v.size())));
  return conv;
}

std::unique_ptr<gpu::cuda::residual::Chain> carrying(const Values& values) {
  const auto channels = static_cast<std::size_t>(values.channels);
  const std::vector<gpu::cuda::RifeNativeConv> layer{{.cin = values.channels,
                                                      .cout = values.channels,
                                                      .weights = std::vector<float>(9 * channels * channels),
                                                      .depth = {},
                                                      .bias = std::vector<float>(channels),
                                                      .slope = std::vector<float>(channels, 1.F),
                                                      .scale = std::vector<float>(channels)}};
  cudaError_t error = cudaSuccess;
  auto chain = gpu::cuda::residual::Chain::create(layer, values.height, values.width, 1, nullptr, error);
  REQUIRE(chain != nullptr);
  const std::vector<std::uint16_t> halves = packed(values, Layout::kPixels, values.channels);
  const std::size_t row = static_cast<std::size_t>(values.width) * channels * sizeof(std::uint16_t);
  const std::size_t gap = static_cast<std::size_t>(chain->gaps().pixels) * channels * sizeof(std::uint16_t);
  REQUIRE(cudaMemcpy2D(chain->input(), row + gap, halves.data(), row, row,
                       static_cast<std::size_t>(values.height), cudaMemcpyHostToDevice) == cudaSuccess);
  REQUIRE(chain->run(nullptr, {}) == cudaSuccess);
  return chain;
}

// --- Between the blocks ---

Given given(const Values& y) {
  const Values z = as_texels(y);
  return {.flow = channels_of(z, 0, 4), .mask = channels_of(z, 4, 1), .features = channels_of(z, 5, 8)};
}

TablesOnCard::TablesOnCard(int height, int width)
    : features_(points(height, width) * 8 * sizeof(std::uint16_t)),
      mask_(points(height, width) * sizeof(std::uint16_t)) {
  for (std::size_t j = 0; j < flows_.size(); ++j) {
    const auto coarser = flows_.size() - 1 - j;
    const int h = height >> coarser, w = width >> coarser;
    flows_[j] = std::make_unique<Device>(points(h, w) * 4 * sizeof(std::uint16_t));
    tables_.flow[j] = {.data = flows_[j]->get(), .height = h, .width = w};
  }
  tables_.features = features_.get();
  tables_.mask = mask_.get();
}

void TablesOnCard::write(int j, const Given& values) {
  upload_half(tables_.flow[j].data, values.flow.v);
  upload_half(tables_.mask, values.mask.v);
  upload_half(tables_.features, values.features.v);
}

}  // namespace kirari::test
