// The launches of the confidence (confidence.h).
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/conv/bands.h"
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

// The middle frame at half the network's size, between two columns of zeros.
constexpr int kThreads = 256;
__global__ void __launch_bounds__(kThreads)
    centre(const Table* table, char* const to, const long row, const int height, const int width) {
  const int i = static_cast<int>(blockIdx.x * kThreads + threadIdx.x), y = i / (width + 2),
            x = i - y * (width + 2);
  if (y >= height) return;
  const Level* const level = &table->frames[kernels::kTfixCenter].levels[1];
  const float px = x - .5F, py = y + .5F;
  const Texel colours = texel(__ldg(&level->colours), px, py),
              first = texel(__ldg(&level->traits[0]), px, py),
              second = texel(__ldg(&level->traits[1]), px, py);
  *reinterpret_cast<uint4*>(to + (y * row + x * 16L)) =
      make_uint4(colours.pair(0), colours.pair(1) & 0xffffU, first.pair(0), second.pair(0));
}

// How many supports a launch has: all that the L2 holds with the middle frame, or, if not one, all of them.
int supports_at_once(std::int64_t support, std::int64_t centre, std::int64_t cache) {
  const auto room = static_cast<std::int64_t>(bands::kCacheShare * static_cast<double>(cache));
  for (const int n : {kSupports, kSupports / 2, kSupports / 3, 1})
    if (centre + n * support <= room) return n;
  return kSupports;
}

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

  cudaError_t load(std::span<const RifeNativeConv> layers) {
    Card card;
    if (const cudaError_t error = read_card(card); error != cudaSuccess) return error;
    blocks_ = card.sms;
    if (const cudaError_t error = allow_shared(head::head, head::kShared); error != cudaSuccess) return error;
    at_once_ = supports_at_once(support_bytes(), plane_bytes(), card.cache);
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
    cudaError_t error = weights_.upload(taps.data(), taps.size() * sizeof(std::uint32_t));
    if (error == cudaSuccess) error = last_.upload(last.data(), last.size() * sizeof(std::uint32_t));
    if (error == cudaSuccess) error = bias_.upload(bias.data(), bias.size() * sizeof(__half2));
    return error;
  }

  std::int64_t workspace_bytes() const override { return plane_bytes() + at_once_ * support_bytes(); }

  cudaError_t run(cudaStream_t stream, const Table* table, const LastFlow& flow, void* out,
                  void* workspace) const override {
    if (flow.height != height_ || flow.width != width_) return cudaErrorInvalidValue;
    const Planes planes = planes_in(static_cast<char*>(workspace));
    const auto points = static_cast<unsigned>(height_ * (width_ + 2));
    centre<<<(points + kThreads - 1) / kThreads, kThreads, 0, stream>>>(table, planes.centre, planes.row16,
                                                                        height_, width_);
    for (int first = 0; first < kSupports; first += at_once_) {
      input::Params in;
      in.frames = table->frames;
      in.first = first;
      in.supports = at_once_;
      in.flow = flow;
      in.flow.scale();
      in.to = planes;
      input::cut(in, blocks_);
      input::assemble<<<blocks_, input::kThreads, input::kShared, stream>>>(in);
      head::Params p;
      p.in = planes;
      p.row2 = width_ * 2L;
      p.next2 = height_ * p.row2;
      p.out = static_cast<char*>(out) + first * p.next2;
      p.w = weights_.as<const uint4>();
      p.last = last_.as<const uint2>();
      p.bias = bias_.as<const char>();
      p.slope = slope_;
      p.last_bias = last_bias_;
      p.first = first;
      p.supports = at_once_;
      p.height = height_;
      p.width = width_;
      const int blocks = head::cut(p, blocks_);
      head::head<<<blocks, head::kThreads, head::kShared, stream>>>(p);
    }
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

  // Bytes from a row to the next in the planes of sixteen bytes per point: the size of a line of the caches.
  long row() const { return align256((width_ + 2) * 16L); }
  std::int64_t plane_bytes() const { return height_ * row(); }
  std::int64_t support_bytes() const { return plane_bytes() * 9 / 4; }
  Planes planes_in(char* at) const {
    Planes p;
    p.row16 = row();
    p.next16 = plane_bytes();
    p.centre = at;
    p.moved = p.centre + p.next16;
    p.apart = p.moved + at_once_ * p.next16;
    p.tail = p.apart + at_once_ * p.next16;
    return p;
  }

  int height_, width_;  // half the network's
  int blocks_ = 1, at_once_ = kSupports;
  float slope_ = 1.F, last_bias_ = 0.F;
  DeviceBuffer weights_, last_, bias_;
};

}  // namespace

std::unique_ptr<Confidence> Confidence::create(std::span<const RifeNativeConv> head, int height, int width,
                                               cudaError_t& error) {
  if (!kernels::tfix_size_valid(height, width) || !Loaded::takes(head)) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto confidence = std::make_unique<Loaded>(height, width);
  error = confidence->load(head);
  return error == cudaSuccess ? std::move(confidence) : nullptr;
}

}  // namespace kirari::gpu::cuda::tfix
