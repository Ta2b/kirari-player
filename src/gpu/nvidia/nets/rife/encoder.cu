// The encoder (encoder.h), a launch per layer. The first and the last have their own kernels, which leave out
// the products by zero of the common ones (kernels/conv/conv.cuh). The first has the image at hand: it
// reduces it and stores its colours for the assembly. The last stores the encoding from the registers of its
// sums. FP32 sums.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/kernels/texel.h"
#include "gpu/nvidia/nets/rife/encoder.h"

namespace kirari::gpu::cuda::rife {
namespace {

using namespace conv_native;

constexpr int kChannels = 16;

// --- First layer ---

// Ten bits per colour, red in the low ones.
__device__ __forceinline__ std::uint32_t ten_bits(float3 v) {
  const auto bits = [](float c) { return static_cast<std::uint32_t>(__saturatef(c) * 1023.F + .5F); };
  return bits(v.x) | bits(v.y) << 10U | bits(v.z) << 20U | 3U << 30U;
}

// The pixel (y, x) of an image of three planes reduced by step: the mean of the four around its centre. Its
// rows have width pixels.
__device__ __forceinline__ float3 pixel(const Params& p, int step, int width, int y, int x) {
  const int first = step / 2 - (step > 1 ? 1 : 0);
  const __half* const at = p.in + static_cast<long>(step * y + first) * width + step * x + first;
  const auto colour = [&](int c) {
    const __half* const from = at + c * p.in_plane;
    if (step == 1) return __half2float(from[0]);
    return ((__half2float(from[0]) + __half2float(from[1])) +
            (__half2float(from[width]) + __half2float(from[width + 1]))) *
           .25F;
  };
  return {colour(0), colour(1), colour(2)};
}

// An RGB tap fits in the first half of K.
__device__ __forceinline__ void mma_k8(Frag<Acc::kF32>& acc, std::uint32_t left, std::uint32_t right,
                                       std::uint32_t weight) {
  const std::uint32_t a[2] = {left, right};
  acc.mma(a, weight);
}

// A tile of 4 × 32 outputs. Of the image it reads, it stores the 8 × 64 pixels under its outputs, and, for an
// image reduced first, those reduced by 2 and by 4 more, which come from other rows of it.
using First = Geometry<3, 2, 1>;
constexpr int kFirstShared = std::max(First::kIR * First::kIC * static_cast<int>(sizeof(uint2)),
                                      First::kTH* kTW*(kChannels + 8) * static_cast<int>(sizeof(__half)));

template <bool Reduced>
__global__ void __launch_bounds__(kThreads, 2)
    from_image(const Params p, const Encoded to, const int reduce) {
  extern __shared__ __align__(16) unsigned char raw[];
  const int thread = static_cast<int>(threadIdx.x), warp = thread / 32, lane = thread % 32;
  const int t = lane & 3, g = lane / 4;
  const int y0 = static_cast<int>(blockIdx.y) * First::kTH, x0 = static_cast<int>(blockIdx.x) * kTW;
  const int step = Reduced ? reduce : 1, width = step * p.iw;
  for (int i = thread; i < First::kIR * First::kIC; i += kThreads) {
    const int row = i / First::kIC, col = i % First::kIC;
    const int y = 2 * y0 - 1 + row, x = 2 * x0 - 1 + col;
    uint2 v{};
    if (y >= 0 && y < p.ih && x >= 0 && x < p.iw) {
      const float3 rgb = pixel(p, step, width, y, x);
      v = make_uint2(ptx::half2_bits(rgb.x, rgb.y), ptx::half2_bits(rgb.z, 0.F));
      if (row >= 1 && row <= 2 * First::kTH && col >= 1 && col <= 2 * kTW)
        to.colours[0][static_cast<long>(y) * texel_row(p.iw) + x] = ten_bits(rgb);
    }
    reinterpret_cast<uint2*>(raw)[i] = v;
  }
  if constexpr (Reduced) {
    if (y0 + warp < p.oh && x0 + lane < p.ow)
      to.colours[1][(y0 + warp) * texel_row(p.ow) + x0 + lane] =
          ten_bits(pixel(p, 2 * step, width, y0 + warp, x0 + lane));
    const int y = y0 / 2 + lane / 16, x = x0 / 2 + lane % 16;
    if (warp == 0 && y < p.oh / 2 && x < p.ow / 2)
      to.colours[2][y * texel_row(p.ow / 2) + x] = ten_bits(pixel(p, 4 * step, width, y, x));
  }
  __syncthreads();
  Frag<Acc::kF32> acc[2][2];
#pragma unroll
  for (int f = 0; f < 2; ++f) {
    acc[f][0].clear();
    acc[f][1].clear();
  }
#pragma unroll
  for (int tap = 0; tap < 9; ++tap) {
    const uint4 w = __ldg(p.w + 32 * tap + lane);
#pragma unroll
    for (int f = 0; f < 2; ++f) {
      std::uint32_t a[2]{};
      if (t < 2) {
        const auto* from = reinterpret_cast<const std::uint32_t*>(raw);
        const int at = 2 * ((2 * warp + tap / 3) * First::kIC + 2 * (16 * f + g) + tap % 3) + t;
        a[0] = from[at];
        a[1] = from[at + 32];
      }
      mma_k8(acc[f][0], a[0], a[1], w.x);
      mma_k8(acc[f][1], a[0], a[1], w.z);
    }
  }
  __syncthreads();
  auto* const out = reinterpret_cast<__half*>(raw);
  stage<kChannels, 1, Acc::kF32>(acc, out, p.bias, warp, lane);
  __syncthreads();
  store<kChannels, 1, Out::kNhwc>(out, p, y0, x0, 0, 0);
}

// --- Last layer ---

// The transposed convolution as one of 3 × 3 at half the size, with four times as many outputs: 2C · py + C ·
// px + c is the channel c of C of the pixel (py, px) of the four an input pixel becomes, its phase. The tap
// (dy, dx) serves it if dy is py or py + 1, dx px or px + 1.
RifeNativeConv by_fours(const RifeNativeConv& conv) {
  const int channels = conv.cout;
  RifeNativeConv out{
      .cin = conv.cin, .cout = 4 * channels, .weights = {}, .bias = {}, .slope = {}, .scale = {}};
  const auto inputs = static_cast<std::size_t>(conv.cin);
  out.weights.resize(static_cast<std::size_t>(out.cout) * 9 * inputs);
  for (int o = 0; o < out.cout; ++o) {
    const int py = o / channels / 2, px = o / channels % 2, c = o % channels;
    for (int tap = 0; tap < 9; ++tap) {
      const int ty = tap / 3 - py, tx = tap % 3 - px;
      if (ty < 0 || ty > 1 || tx < 0 || tx > 1) continue;
      const int from = (3 - py - 2 * ty) * 4 + (3 - px - 2 * tx);
      std::copy_n(
          conv.weights.begin() +
              static_cast<std::ptrdiff_t>((static_cast<std::size_t>(c * 16 + from)) * inputs),
          inputs,
          out.weights.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(o * 9 + tap) * inputs));
    }
    out.bias.push_back(conv.bias[static_cast<std::size_t>(c)]);
  }
  return out;
}

// A tile of 4 × 32 inputs, of four pixels each. The outputs by tiles of eight: with 4 channels, those of both
// phases of a row; with 16, half of those of one phase.
using Last = Geometry<3, 1, 1>;
constexpr int kLastShared = smem_bytes(kChannels, kChannels, 3, 1, 1);

template <int Channels>
struct Phases {
  static_assert(Channels == 4 || Channels == 16);
  static constexpr int kTiles = 4 * Channels / 8;
  __host__ __device__ static constexpr bool serves(int tile, int tap) {
    const int phase = 8 * tile / Channels, dy = tap / 3 - phase / 2, dx = tap % 3 - phase % 2;
    return (dy == 0 || dy == 1) && (Channels == 4 || dx == 0 || dx == 1);
  }
};

// Two channels of a pixel.
__device__ __forceinline__ std::uint32_t texel_of(float2 v, float2 bias) {
  return ptx::half2_bits(v.x + bias.x, v.y + bias.y);
}

// stride: from a pair of channels to the next one in to.pairs, at the size of the encoding, then reduced.
template <int Channels>
__global__ void __launch_bounds__(kThreads, 2)
    to_texels(const Params p, const Encoded to, const std::size_t stride, const std::size_t half_stride) {
  using F = Phases<Channels>;
  constexpr int kLd = kChannels + 8;
  extern __shared__ __align__(16) unsigned char raw[];
  auto* const s = reinterpret_cast<__half*>(raw);
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y0 = static_cast<int>(blockIdx.y) * Last::kTH, x0 = static_cast<int>(blockIdx.x) * kTW;
  load_nhwc<kChannels, 1, Last::kIR, Last::kIC>(s, p, 0, y0 - 1, x0 - 1);
  cp_async_wait_all();
  __syncthreads();
  Frag<Acc::kF32> acc[2][F::kTiles];
#pragma unroll
  for (int f = 0; f < 2; ++f)
#pragma unroll
    for (int tile = 0; tile < F::kTiles; ++tile) acc[f][tile].clear();
#pragma unroll
  for (int tap = 0; tap < 9; ++tap) {
    uint4 w[F::kTiles / 2];
#pragma unroll
    for (int two = 0; two < F::kTiles / 2; ++two)
      if (F::serves(2 * two, tap) || F::serves(2 * two + 1, tap))
        w[two] = __ldg(p.w + 32 * (9 * two + tap) + lane);
#pragma unroll
    for (int f = 0; f < 2; ++f) {
      const int at = ((warp + tap / 3) * Last::kIC + 16 * f + tap % 3 + (lane & 15)) * kLd + (lane >> 4) * 8;
      std::uint32_t a[4];
      ldmatrix4(a, smem_u32(s) + static_cast<std::uint32_t>(2 * at));
#pragma unroll
      for (int two = 0; two < F::kTiles / 2; ++two) {
        if (F::serves(2 * two, tap)) acc[f][2 * two].mma(a, w[two].x, w[two].y);
        if (F::serves(2 * two + 1, tap)) acc[f][2 * two + 1].mma(a, w[two].z, w[two].w);
      }
    }
  }
  // A lane has two channels of a pixel out of eight, at each phase: with 4 channels, those of one phase of a
  // row or of the other.
  const int y = y0 + warp, t = lane & 3;
  if (y >= p.oh) return;
  const float2* const bias = reinterpret_cast<const float2*>(p.bias);
#pragma unroll
  for (int f = 0; f < 2; ++f)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int x = x0 + 16 * f + 8 * h + lane / 4;
      if (x >= p.ow) continue;
      const long row = texel_row(2 * p.ow);
      if constexpr (Channels == 4) {
#pragma unroll
        for (int py = 0; py < 2; ++py)
          to.pairs[0][(t & 1) * stride + (2 * y + py) * row + 2 * x + t / 2] =
              texel_of(acc[f][py].pair(h), __ldg(bias + (t & 1)));
      } else {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int pair = 4 * half + t;
          const float2 b = __ldg(bias + pair);
          float2 sum{};
#pragma unroll
          for (int py = 0; py < 2; ++py) {
            const float2 left = acc[f][4 * py + half].pair(h), right = acc[f][4 * py + 2 + half].pair(h);
            sum = {sum.x + left.x + right.x, sum.y + left.y + right.y};
            *reinterpret_cast<uint2*>(to.pairs[0] + (pair * stride + (2 * y + py) * row + 2 * x)) =
                make_uint2(texel_of(left, b), texel_of(right, b));
          }
          to.pairs[1][pair * half_stride + static_cast<long>(y) * texel_row(p.ow) + x] =
              texel_of({.25F * sum.x, .25F * sum.y}, b);
        }
      }
    }
}

// --- Launches ---

dim3 tiles_of(int rows, int height, int width) {
  return {static_cast<unsigned>((width + kTW - 1) / kTW), static_cast<unsigned>((height + rows - 1) / rows)};
}

struct Layer {
  DeviceBuffer weights, bias, slope;
};

// Channels: of the encoding.
template <int Channels>
class Loaded final : public Encoder {
 public:
  Loaded(int height, int width, int reduce) : height_(height), width_(width), reduce_(reduce) {}

  static bool takes(std::span<const RifeNativeConv> layers) {
    if (layers.size() != 4) return false;
    for (std::size_t i = 0; i < 4; ++i) {
      const RifeNativeConv& l = layers[i];
      const bool first = i == 0, last = i == 3;
      if (l.cin != (first ? 3 : kChannels) || l.cout != (last ? Channels : kChannels) ||
          l.transposed != last || l.stride != (first || last ? 2 : 1) || l.slope.empty() != last ||
          !l.scale.empty())
        return false;
    }
    return true;
  }

  cudaError_t load(std::span<const RifeNativeConv> convs, cudaStream_t stream) {
    for (std::size_t i = 0; i < layers_.size(); ++i) {
      const RifeNativeConv conv = i == 3 ? by_fours(convs[i]) : convs[i];
      Layer& layer = layers_[i];
      const Dense dense = dense_weights(conv, Kind::kSame, kChannels);
      const std::vector<std::uint32_t> weights = packed_weights(dense, kChannels);
      cudaError_t error =
          layer.weights.upload(weights.data(), weights.size() * sizeof(std::uint32_t), stream);
      if (error == cudaSuccess)
        error = layer.bias.upload(dense.bias.data(), dense.bias.size() * sizeof(float), stream);
      if (error == cudaSuccess && !conv.slope.empty())
        error = layer.slope.upload(conv.slope.data(), conv.slope.size() * sizeof(float), stream);
      if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
  }

  // Two tensors that take turns between the layers.
  std::int64_t workspace_bytes() const override { return 2 * tensor_bytes(); }

  cudaError_t run(cudaStream_t stream, const void* image, const Encoded& to, void* workspace) const override {
    auto* const ws = static_cast<std::byte*>(workspace);
    __half* const turn[2] = {reinterpret_cast<__half*>(ws), reinterpret_cast<__half*>(ws + tensor_bytes())};
    const int h = height_ / 2, w = width_ / 2;
    Params p = params(0, static_cast<const __half*>(image), turn[0]);
    p.ih = height_;
    p.iw = width_;
    p.in_plane = static_cast<long>(reduce_) * height_ * reduce_ * width_;
    constexpr bool kReduced = Channels == 16;
    from_image<kReduced><<<tiles_of(First::kTH, h, w), kThreads, kFirstShared, stream>>>(p, to, reduce_);
    constexpr int kRows = 2;  // per warp, of the common kernel
    const Launch middle = pick_for(Kind::kSame, kChannels, kChannels, kRows);
    for (int i = 1; i < 3; ++i)
      middle(tiles_of(kWarps * kRows, h, w), smem_bytes(kChannels, kChannels, 3, 1, kRows), stream,
             params(i, turn[i - 1], turn[i % 2]));
    to_texels<Channels><<<tiles_of(Last::kTH, h, w), kThreads, kLastShared, stream>>>(
        params(3, turn[0], nullptr), to, Textures::stride(height_, width_), Textures::stride(h, w));
    return cudaGetLastError();
  }

 private:
  std::int64_t tensor_bytes() const {
    return align256(std::int64_t{height_ / 2} * (width_ / 2) * kChannels * static_cast<int>(sizeof(__half)));
  }
  Params params(int i, const __half* from, __half* to) const {
    const Layer& layer = layers_[static_cast<std::size_t>(i)];
    Params p;
    p.in = from;
    p.out = to;
    p.ih = p.oh = height_ / 2;
    p.iw = p.ow = width_ / 2;
    p.in_ld = p.out_ld = p.out_ch = p.cin = kChannels;
    p.w = layer.weights.as<const uint4>();
    p.bias = layer.bias.as<const float>();
    p.slope = layer.slope.as<const float>();
    return p;
  }

  int height_, width_, reduce_;
  std::array<Layer, 4> layers_;
};

template <int Channels>
std::unique_ptr<Encoder> loaded(std::span<const RifeNativeConv> layers, int height, int width, int reduce,
                                cudaStream_t stream, cudaError_t& error) {
  if (!Loaded<Channels>::takes(layers)) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto encoder = std::make_unique<Loaded<Channels>>(height, width, reduce);
  error = encoder->load(layers, stream);
  return error == cudaSuccess ? std::move(encoder) : nullptr;
}

}  // namespace

std::unique_ptr<Encoder> Encoder::create(std::span<const RifeNativeConv> layers, int height, int width,
                                         int reduce, cudaStream_t stream, cudaError_t& error) {
  if (height <= 0 || width <= 0 || height % 2 != 0 || width % 2 != 0 ||
      (reduce != 1 && (reduce % 4 != 0 || height % 4 != 0 || width % 4 != 0))) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  return reduce == 1 ? loaded<4>(layers, height, width, reduce, stream, error)
                     : loaded<16>(layers, height, width, reduce, stream, error);
}

}  // namespace kirari::gpu::cuda::rife
