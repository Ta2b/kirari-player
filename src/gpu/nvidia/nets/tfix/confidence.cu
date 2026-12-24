// The launches of the confidence (confidence.h).
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/nets/tfix/confidence.h"
#include "gpu/nvidia/nets/tfix/confidence_head.cuh"
#include "gpu/nvidia/nets/tfix/confidence_input.cuh"

namespace kirari::gpu::cuda::tfix {
namespace {

using conv_native::align256;

constexpr int kSupports = kernels::kTfixSupports, kInputs = 25, kInside = 32, kLayers = 3;
// The input of the graph that each channel of the planes holds (confidence.h). The graph puts the colours of
// the middle frame, those of the support, how far apart they are, the traits the same way, then the flow,
// across and down, its norm, and the time.
constexpr std::array<int, kInputs - 1> kInputOf{0, 1, 2, 21, 9,  10, 11, 12,   // centre
                                                3, 4, 5, 22, 13, 14, 15, 16,   // moved
                                                6, 7, 8, 23, 17, 18, 19, 20};  // apart

__half2 halves(float a, float b) {
  return __floats2half2_rn(a, b);
}

class Loaded final : public Confidence {
 public:
  Loaded(int height, int width) : height_(height / 2), width_(width / 2) {}

  static bool takes(std::span<const RifeNativeConv> head) {
    if (head.size() != kLayers) return false;
    for (std::size_t i = 0; i < head.size(); ++i) {
      const RifeNativeConv& l = head[i];
      const bool last = i + 1 == head.size();
      if (l.cin != (i == 0 ? kInputs : kInside) || l.cout != (last ? 1 : kInside) || l.transposed ||
          l.stride != 1 || !l.scale.empty() || l.slope.empty() != last)
        return false;
      if (std::ranges::any_of(l.slope, [&](float v) { return v != head[0].slope[0] || !(v <= 1.F); }))
        return false;
    }
    return true;
  }

  cudaError_t load(std::span<const RifeNativeConv> layers, cudaStream_t stream) {
    Card card;
    if (const cudaError_t error = read_card(card); error != cudaSuccess) return error;
    blocks_ = card.sms;
    if (const cudaError_t error = allow_shared(head::head, head::kShared); error != cudaSuccess) return error;
    slope_ = layers[0].slope[0];
    last_bias_ = layers[2].bias[0];
    const auto weight = [&](std::size_t layer, int o, int tap, int c) -> std::uint32_t {
      const RifeNativeConv& l = layers[layer];
      const __half v = __float2half_rn(l.weights[static_cast<std::size_t>((o * 9 + tap) * l.cin + c)]);
      return *reinterpret_cast<const std::uint16_t*>(&v);
    };
    std::vector<std::uint32_t> taps;
    for (std::size_t layer = 0; layer < 2; ++layer) {
      const std::vector<std::uint32_t> of_layer = residual::pack<32, 4>([&](int o, int tap, int c) {
        if (layer == 1) return weight(1, o, tap, c);
        return c < kInputs - 1 ? weight(0, o, tap, kInputOf[static_cast<std::size_t>(c)]) : 0U;
      });
      taps.insert(taps.end(), of_layer.begin(), of_layer.end());
    }
    const std::vector<std::uint32_t> last =
        head::pack_last([&](int tap, int c) { return weight(2, 0, tap, c); });
    const std::vector<__half2> bias = biases(layers[0], layers[1]);
    cudaError_t error = weights_.upload(taps.data(), taps.size() * sizeof(std::uint32_t), stream);
    if (error == cudaSuccess) error = last_.upload(last.data(), last.size() * sizeof(std::uint32_t), stream);
    if (error == cudaSuccess) error = bias_.upload(bias.data(), bias.size() * sizeof(__half2), stream);
    return error;
  }

  std::int64_t workspace_bytes(const Band& band) const override {
    return kSupports * support_bytes(band.columns);
  }

  cudaError_t run(cudaStream_t stream, const Places& places, const Band& band,
                  void* workspace) const override {
    const BlockFlow& flow = places.flows.back();
    if (flow.height != height_ || flow.width != width_) return cudaErrorInvalidValue;
    const Planes planes = planes_in(static_cast<char*>(workspace), places.centre.back(), band);
    input::Params in;
    in.frames = places.table->frames;
    in.flow = flow;
    in.to = planes;
    input::cut(in, blocks_);
    input::assemble<<<blocks_, input::kThreads, input::kShared, stream>>>(in);
    head::Params p;
    p.in = planes;
    p.row2 = width_ * 2L;
    p.next2 = height_ * p.row2;
    p.out = static_cast<char*>(places.confidence);
    p.w = weights_.as<const uint4>();
    p.last = last_.as<const uint2>();
    p.bias = bias_.as<const char>();
    p.slope = slope_;
    p.last_bias = last_bias_;
    p.height = height_;
    p.width = width_;
    p.first = band.first;
    p.strips = band.strips;
    const int blocks = head::cut(p, blocks_);
    head::head<<<blocks, head::kThreads, head::kShared, stream>>>(p);
    return cudaGetLastError();
  }

 private:
  // What the head's kernel adds to the sums of the two first layers (head::bias_at).
  static std::vector<__half2> biases(const RifeNativeConv& first, const RifeNativeConv& second) {
    std::vector<__half2> to;
    const auto sum = [&](int support, int row, int column, int o) {
      double v = first.bias[static_cast<std::size_t>(o)];
      for (int tap = 0; tap < 9; ++tap) {
        const int y = tap / 3 - 1, x = tap % 3 - 1;  // outside the image, no time
        if ((row == 0 && y < 0) || (row == 2 && y > 0) || (column == 0 && x < 0) || (column == 2 && x > 0))
          continue;
        v += static_cast<double>(
                 first.weights[static_cast<std::size_t>((o * 9 + tap) * kInputs + kInputs - 1)]) *
             kernels::kTfixTime[static_cast<std::size_t>(support)];
      }
      return static_cast<float>(v);
    };
    for (int k = 0; k < kSupports; ++k)
      for (int at = 0; at < head::kCases; ++at)
        for (int o = 0; o < kInside; o += 2)
          to.push_back(halves(sum(k, at / 3, at % 3, o), sum(k, at / 3, at % 3, o + 1)));
    for (std::size_t o = 0; o < kInside; o += 2) to.push_back(halves(second.bias[o], second.bias[o + 1]));
    return to;
  }

  static std::int64_t row_bytes(int columns) { return align256(columns * 16L); }
  std::int64_t support_bytes(int columns) const { return height_ * row_bytes(columns) * 9 / 4; }
  Planes planes_in(char* at, const Centre& centre, const Band& band) const {
    Planes p;
    p.centre = centre.points;
    p.centre_row = centre.row;
    p.row16 = row_bytes(band.columns);
    p.next16 = height_ * p.row16;
    p.moved = at;
    p.apart = p.moved + kSupports * p.next16;
    p.tail = p.apart + kSupports * p.next16;
    p.left = band.left;
    p.columns = band.columns;
    return p;
  }

  int height_, width_;  // half the network's
  int blocks_ = 1;
  float slope_ = 1.F, last_bias_ = 0.F;
  DeviceBuffer weights_, last_, bias_;
};

}  // namespace

std::unique_ptr<Confidence> Confidence::create(std::span<const RifeNativeConv> head, int height, int width,
                                               cudaStream_t stream, cudaError_t& error) {
  if (!kernels::tfix_size_valid(height, width) || !Loaded::takes(head)) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto confidence = std::make_unique<Loaded>(height, width);
  error = confidence->load(head, stream);
  return error == cudaSuccess ? std::move(confidence) : nullptr;
}

}  // namespace kirari::gpu::cuda::tfix
