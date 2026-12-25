#include "gpu/vulkan/backend/nets/gmfss/flow_weights.h"

#include <bit>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>

#include "kernels/ref/half.h"
#include "kernels/spec/gmflow_windows.h"

namespace kirari::gpu::vk::gmflow {
namespace {

using kernels::ref::float_to_half;

constexpr std::size_t kChannels = onnx::kGmflowModel;

// A matrix [output][input] of 128 × 128 values, by rows.
using Matrix = std::span<const float>;

std::vector<float> rounded(std::span<const double> values) {
  std::vector<float> out;
  out.reserve(values.size());
  for (const double v : values) out.push_back(static_cast<float>(v));
  return out;
}

// aᵀ · b, times scale.
std::vector<float> transposed_by(Matrix a, Matrix b, double scale) {
  std::vector<double> sum(kChannels * kChannels, 0.0);
  for (std::size_t k = 0; k < kChannels; ++k) {
    for (std::size_t o = 0; o < kChannels; ++o) {
      const double by = static_cast<double>(a[k * kChannels + o]) * scale;
      for (std::size_t i = 0; i < kChannels; ++i)
        sum[o * kChannels + i] += by * static_cast<double>(b[k * kChannels + i]);
    }
  }
  return rounded(sum);
}

// a · b.
std::vector<float> product(Matrix a, Matrix b) {
  std::vector<double> sum(kChannels * kChannels, 0.0);
  for (std::size_t o = 0; o < kChannels; ++o) {
    for (std::size_t k = 0; k < kChannels; ++k) {
      const auto by = static_cast<double>(a[o * kChannels + k]);
      for (std::size_t i = 0; i < kChannels; ++i)
        sum[o * kChannels + i] += by * static_cast<double>(b[k * kChannels + i]);
    }
  }
  return rounded(sum);
}

// aᵀ · v.
std::vector<float> transposed_by_vector(Matrix a, std::span<const float> v) {
  std::vector<double> sum(kChannels, 0.0);
  for (std::size_t k = 0; k < kChannels; ++k)
    for (std::size_t o = 0; o < kChannels; ++o)
      sum[o] += static_cast<double>(a[k * kChannels + o]) * static_cast<double>(v[k]);
  return rounded(sum);
}

// The matrix input by input, as the kernels read it.
void put_matrix(Halves& to, Matrix m) {
  for (std::size_t i = 0; i < kChannels; ++i)
    for (std::size_t o = 0; o < kChannels; ++o) to.push_back(float_to_half(m[o * kChannels + i]));
}

void put(Halves& to, std::span<const float> values) {
  for (const float v : values) to.push_back(float_to_half(v));
}

}  // namespace

Halves halves_of(std::span<const float> values) {
  Halves out;
  put(out, values);
  return out;
}

Folded folded(const onnx::GmflowAttentionLayer& layer, float scale) {
  const std::span<const float> qkv(layer.qkv);
  const Matrix q = qkv.first(kChannels * kChannels);
  const Matrix k = qkv.subspan(kChannels * kChannels, kChannels * kChannels);
  const Matrix v = qkv.last(kChannels * kChannels);
  return {.queries = transposed_by(k, q, static_cast<double>(scale) * std::numbers::log2e),
          .merge = product(layer.merge, v)};
}

Halves attention_weights(const onnx::GmflowAttentionLayer& layer, float scale) {
  const Folded matrices = folded(layer, scale);
  Halves out;
  out.reserve((2 * kChannels + 2) * kChannels);
  put_matrix(out, matrices.queries);
  put_matrix(out, matrices.merge);
  put(out, layer.gamma);
  put(out, layer.beta);
  return out;
}

Halves mlp_weights(const onnx::GmflowMlpLayer& layer, int hidden) {
  const auto units = static_cast<std::size_t>(hidden);
  Halves out;
  out.reserve((3 * units + 2) * kChannels);
  for (std::size_t n = 0; n < units; ++n) {
    put(out, std::span(layer.w1).subspan(n * 2 * kChannels, 2 * kChannels));
    for (std::size_t o = 0; o < kChannels; ++o) out.push_back(float_to_half(layer.w2[o * units + n]));
  }
  put(out, layer.gamma);
  put(out, layer.beta);
  return out;
}

onnx::GmflowProjection folded(const onnx::GmflowPropagation& projections) {
  const onnx::GmflowProjection& q = projections.query;
  const std::vector<float> keys = product(projections.keys.weights, q.weights);
  return {.weights = transposed_by(keys, q.weights, 1.0), .bias = transposed_by_vector(keys, q.bias)};
}

Halves global_weights(const onnx::GmflowPropagation& projections) {
  const onnx::GmflowProjection queries = folded(projections);
  Halves out;
  put_matrix(out, queries.weights);
  put(out, queries.bias);
  return out;
}

Halves local_weights(const onnx::GmflowPropagation& projections) {
  const onnx::GmflowProjection& q = projections.query;
  const onnx::GmflowProjection& k = projections.keys;
  Halves out;
  put_matrix(out, transposed_by(k.weights, q.weights, 1.0));
  put(out, transposed_by_vector(k.weights, q.bias));
  put(out, transposed_by_vector(q.weights, k.bias));
  double alone = 0.0;
  for (std::size_t c = 0; c < kChannels; ++c)
    alone += static_cast<double>(q.bias[c]) * static_cast<double>(k.bias[c]);
  const auto word = std::bit_cast<std::uint32_t>(static_cast<float>(alone));
  // One line of sixteen bytes, the float first.
  out.push_back(static_cast<std::uint16_t>(word & 0xFFFFU));
  out.push_back(static_cast<std::uint16_t>(word >> 16U));
  out.resize(out.size() + 6, 0);
  return out;
}

Halves positions(int window_height, int window_width) {
  constexpr int kAxis = onnx::kGmflowModel / 2;
  Halves out;
  for (const int length : {window_height, window_width}) {
    for (int j = 0; j < length; ++j) {
      // The end of the window is worth 2π.
      const double place = (j + 1) / (length + 1e-6) * 2.0 * std::numbers::pi;
      for (int c = 0; c < kAxis; ++c) {
        const int pair = c / 2;  // a sine, then its cosine
        const double angle = place / std::pow(10000.0, 2.0 * pair / kAxis);
        out.push_back(float_to_half(static_cast<float>(c % 2 == 0 ? std::sin(angle) : std::cos(angle))));
      }
    }
  }
  return out;
}

std::vector<std::uint32_t> attention_jobs(int height, int width, int splits, bool shifted) {
  constexpr int kQueries = 64;  // of a group
  std::vector<std::uint32_t> jobs;
  for (const kernels::gmflow::Part& part : kernels::gmflow::parts(height, width, splits, shifted)) {
    for (int first = 0; first < part.tokens(); first += kQueries) {
      for (const int word : {part.top * width + part.left, part.columns, part.rows, first})
        jobs.push_back(static_cast<std::uint32_t>(word));
    }
  }
  return jobs;
}

}  // namespace kirari::gpu::vk::gmflow
