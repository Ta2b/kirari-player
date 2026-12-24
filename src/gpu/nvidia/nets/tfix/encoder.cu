// The encoder (encoder.h), in one launch (kernels/conv/encoder.cuh) and in f16 sums. The last convolution has
// four outputs, half of those of a product: a lane keeps the rows of one parity, and a product serves two of
// them.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/conv/encoder.cuh"
#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/nets/tfix/encoder.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda::tfix {
namespace {

using conv_native::Acc;

using encoder::kLayers;

struct Params : encoder::Params {
  std::uint32_t* encoded = nullptr;  // two words per feature
};

// --- The frame ---

// The mean of its pixels by fours. A lane has four of them in a row, of each colour, and those below.
struct Mean {
  struct Asked {
    uint2 of[3][2];
  };
  template <class W>
  __device__ __forceinline__ static void start(const W& /*w*/) {}
  template <class W>
  __device__ __forceinline__ static Asked ask(const W& w, const typename W::Spot& at) {
    const int x = w.column(at.strip, w.loaded());
    Asked v{};
    if (at.y >= 0 && resident::within(x, w.p.width)) {
      const char* from = w.p.in + (2 * (2 * at.y + (w.lane >> 4)) * w.p.in_row + 8 * x);
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        v.of[c][0] = __ldg(reinterpret_cast<const uint2*>(from));
        v.of[c][1] = __ldg(reinterpret_cast<const uint2*>(from + w.p.in_row));
        from += w.p.in_plane;
      }
    }
    return v;
  }
  __device__ __forceinline__ static float2 mean(const uint2 (&v)[2]) {
    const float2 a = ptx::unpack_half2(v[0].x), b = ptx::unpack_half2(v[0].y), c = ptx::unpack_half2(v[1].x),
                 d = ptx::unpack_half2(v[1].y);
    return {.25F * ((a.x + a.y) + (c.x + c.y)), .25F * ((b.x + b.y) + (d.x + d.y))};
  }
  __device__ __forceinline__ static encoder::Two pixels(const Asked& v) {
    const float2 r = mean(v.of[0]), g = mean(v.of[1]), b = mean(v.of[2]);
    return {ptx::half2_bits(r.x, r.y), ptx::half2_bits(g.x, g.y), ptx::half2_bits(b.x, b.y)};
  }
  template <class W>
  __device__ __forceinline__ static void image(const W& w, const Asked& v, int i,
                                               const typename W::Spot& at) {
    encoder::keep_colours(w, ten_bits_by_two(mean(v.of[0]), mean(v.of[1]), mean(v.of[2])), i, at);
  }
};

// --- The network ---

template <class Image>
struct Net : Image {
  using Params = tfix::Params;
  static constexpr int kTaps = 18, kWords = kTaps + 1;
  using Sums = conv_native::Frag<Acc::kF16>;  // of the row that the inputs to come finish or go on with

  __device__ __forceinline__ static void clear(Sums& sum) { sum.clear(); }
  // The inputs of the unit i finish the row i - 1 and start the row i + 1, of one parity, and are in the
  // middle of the row i. Outputs 0 to 3 are those of the even units.
  template <class W, class Spots>
  __device__ __forceinline__ static void last(const W& w, Sums& sum, const encoder::Columns& a,
                                              const encoder::Held<kWords>& b, int i, const Spots& spot) {
    const auto ends = [&](int half) { return ((i ^ half) & 1) != 0; };
    const bool weights_end = ends(w.lane >> 4), sums_end = ends(w.lane >> 1);
    const auto tap = [&](int dy, int dx, int k) { return b[encoder::kLastAt + 2 * (3 * dy + dx) + k]; };
#pragma unroll
    for (int dx = 0; dx < 3; ++dx)
      sum.mma(a[dx], weights_end ? tap(2, dx, 0) : tap(1, dx, 0),
              weights_end ? tap(2, dx, 1) : tap(1, dx, 1));
    const auto at = spot(i - 1);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int x = w.warp * encoder::kTile + (w.lane >> 2) + 8 * h;
      const int to = 2 * (at.y * w.p.width + w.column(at.strip, x)) + (w.lane & 1);
      w.give(sums_end && w.gives(i - 1, at, x), w.p.encoded + to,
             W::biased(sum, b[encoder::kLastAt + kTaps], h));
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) sum.r[h] = sums_end ? 0U : sum.r[h];
#pragma unroll
    for (int dx = 0; dx < 3; ++dx)
      sum.mma(a[dx], weights_end ? tap(0, dx, 0) : 0U, weights_end ? tap(0, dx, 1) : 0U);
  }
  // The words of a lane.
  static std::uint32_t word(const conv_native::Dense& dense, int at, int lane) {
    if (at == kTaps) {
      const auto bias = [&](int c) -> std::uint32_t {
        return __half_as_ushort(__float2half_rn(dense.bias[static_cast<std::size_t>(c)]));
      };
      return bias(lane % 2 * 2) | bias(lane % 2 * 2 + 1) << 16U;
    }
    const int input = 2 * (lane % 4) + 8 * (at % 2);
    const auto of = [&](int c) { return dense.bits(lane / 4 % 4, at / 2, c); };
    return of(input) | of(input + 1) << 16U;
  }
};
using Full = Net<encoder::Whole>;
using Half = Net<Mean>;

__global__ void __launch_bounds__(encoder::kThreads, 1) tfix_encoder(const Params p) {
  extern __shared__ __align__(16) unsigned char raw[];
  encoder::Worker<Full>(p, raw).run();
}
__global__ void __launch_bounds__(encoder::kThreads, 1) tfix_encoder_half(const Params p) {
  extern __shared__ __align__(16) unsigned char raw[];
  encoder::Worker<Half>(p, raw).run();
}

// --- Launches ---

bool takes(const RifeNativePiece& layers) {
  return encoder::takes(layers) && layers[3].cout == kernels::kTfixTraits && layers[3].stride == 1 &&
         !layers[3].transposed;
}

class OneLaunch final : public Encoder {
 public:
  OneLaunch(int height, int width, bool half) : height_(height), width_(width), half_(half) {}

  cudaError_t load(const RifeNativePiece& layers, cudaStream_t stream) {
    std::array<conv_native::Dense, kLayers> dense;
    for (std::size_t i = 0; i < kLayers; ++i)
      dense[i] = conv_native::dense_weights(layers[i], conv_native::Kind::kSame, encoder::kChannels);
    const std::vector<std::uint32_t> packed =
        encoder::pack<Full>(dense, [&](int at, int lane) { return Full::word(dense[3], at, lane); });
    if (const cudaError_t error =
            weights_.upload(packed.data(), packed.size() * sizeof(std::uint32_t), stream);
        error != cudaSuccess)
      return error;
    Card card;
    if (const cudaError_t error = read_card(card); error != cudaSuccess) return error;
    encoder::cut(params_, height_ / 2, width_ / 2);
    const int scale = half_ ? 2 : 1;
    params_.in_row = scale * width_ * static_cast<int>(sizeof(__half));
    params_.in_plane = static_cast<long>(scale * height_) * params_.in_row;
    params_.w = weights_.as<const uint4>();
    params_.slope = layers[0].slope.front();
    blocks_ = std::min(card.sms, params_.units);
    return half_ ? allow_shared(tfix_encoder_half, encoder::kShared)
                 : allow_shared(tfix_encoder, encoder::kShared);
  }

  std::int64_t encoded_bytes() const override {
    return std::int64_t{height_ / 2} * (width_ / 2) * kernels::kTfixTraits * static_cast<int>(sizeof(__half));
  }

  cudaError_t run(cudaStream_t stream, const void* frame, std::uint32_t* colours,
                  void* encoded) const override {
    Params p = params_;
    p.in = static_cast<const char*>(frame);
    p.colours = colours;
    p.encoded = static_cast<std::uint32_t*>(encoded);
    const auto blocks = static_cast<unsigned>(blocks_);
    if (half_)
      tfix_encoder_half<<<blocks, encoder::kThreads, encoder::kShared, stream>>>(p);
    else
      tfix_encoder<<<blocks, encoder::kThreads, encoder::kShared, stream>>>(p);
    return cudaGetLastError();
  }

 private:
  int height_, width_;
  bool half_;
  int blocks_ = 1;
  Params params_;
  DeviceBuffer weights_;
};

}  // namespace

std::unique_ptr<Encoder> Encoder::create(const RifeNativePiece& layers, int height, int width, bool half,
                                         cudaStream_t stream, cudaError_t& error) {
  if (height <= 0 || width <= 0 || height % 2 != 0 || width % 2 != 0 || !takes(layers)) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto encoder = std::make_unique<OneLaunch>(height, width, half);
  error = encoder->load(layers, stream);
  return error == cudaSuccess ? std::move(encoder) : nullptr;
}

}  // namespace kirari::gpu::cuda::tfix
