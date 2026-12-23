// The encoder of RIFE (encoder.h), a launch per layer. The first and the last have their own kernels, which
// leave out the products by zero of the common ones (kernels/conv/conv.cuh); the first, which has the image
// at hand, also stores its colours for the assembly, the last stores the encoding. FP32 sums.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/nets/rife/encoder.h"
#include "gpu/nvidia/nets/rife/plan.h"

namespace kirari::gpu::cuda::rife {
namespace {

using namespace conv_native;

constexpr int kChannels = 16;

// --- First layer ---

// Ten bits per colour, red in the low ones.
__device__ __forceinline__ std::uint32_t ten_bits(const __half (&v)[3]) {
  std::uint32_t texel = 3U << 30U;
#pragma unroll
  for (int c = 0; c < 3; ++c)
    texel |= static_cast<std::uint32_t>(__saturatef(__half2float(v[c])) * 1023.F + .5F) << (10U * c);
  return texel;
}

// An RGB tap fits in the first half of K.
__device__ __forceinline__ void mma_k8(Frag<Acc::kF32>& acc, std::uint32_t left, std::uint32_t right,
                                       std::uint32_t weight) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(acc.r[0]), "+f"(acc.r[1]), "+f"(acc.r[2]), "+f"(acc.r[3])
      : "r"(left), "r"(right), "r"(weight));
}

// A tile of 4 × 32 outputs. Of the image it reads, it stores the 8 × 64 pixels under its outputs.
using First = Geometry<3, 2, 1>;
constexpr int kFirstShared = std::max(First::kIR * First::kIC * static_cast<int>(sizeof(uint2)),
                                      First::kTH* kTW*(kChannels + 8) * static_cast<int>(sizeof(__half)));

__global__ void __launch_bounds__(kThreads, 2) from_image(const Params p, std::uint32_t* const colours) {
  extern __shared__ __align__(16) unsigned char raw[];
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int t = lane & 3, g = lane / 4;
  const int y0 = static_cast<int>(blockIdx.y) * First::kTH, x0 = static_cast<int>(blockIdx.x) * kTW;
  for (int i = static_cast<int>(threadIdx.x); i < First::kIR * First::kIC; i += kThreads) {
    const int row = i / First::kIC, col = i % First::kIC;
    const int y = 2 * y0 - 1 + row, x = 2 * x0 - 1 + col;
    uint2 v{};
    if (y >= 0 && y < p.ih && x >= 0 && x < p.iw) {
      const long at = static_cast<long>(y) * p.iw + x;
      const __half rgb[3] = {p.in[at], p.in[at + p.in_plane], p.in[at + 2 * p.in_plane]};
      v = make_uint2(__half_as_ushort(rgb[0]) | static_cast<std::uint32_t>(__half_as_ushort(rgb[1])) << 16U,
                     __half_as_ushort(rgb[2]));
      if (row >= 1 && row <= 2 * First::kTH && col >= 1 && col <= 2 * kTW) colours[at] = ten_bits(rgb);
    }
    reinterpret_cast<uint2*>(raw)[i] = v;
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

// Two channels of the encoding in a texel, signed and normalised over kEncodingScale.
__device__ __forceinline__ std::uint32_t signed_bits(__half2 v) {
  const auto bits = [](float x) {
    const float over = fminf(fmaxf(x * (1.F / kEncodingScale), -1.F), 1.F);
    return static_cast<std::uint32_t>(__float2int_rn(over * 32767.F)) & 0xffffU;
  };
  const float2 f = __half22float2(v);
  return bits(f.x) | bits(f.y) << 16U;
}

// The transposed convolution as one of 3 × 3 at half the size with 16 outputs: 4 · (2 py + px) + c is the
// channel c of the pixel (py, px) of the four an input pixel becomes. The tap (dy, dx) serves it if dy is py
// or py + 1, dx px or px + 1.
RifeNativeConv by_fours(const RifeNativeConv& conv) {
  RifeNativeConv out{.cin = conv.cin, .cout = 16, .weights = {}, .bias = {}, .slope = {}, .scale = {}};
  const auto inputs = static_cast<std::size_t>(conv.cin);
  out.weights.resize(std::size_t{16} * 9 * inputs);
  for (int o = 0; o < 16; ++o) {
    const int py = o >> 3, px = o >> 2 & 1, c = o & 3;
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

// A tile of 4 × 32 inputs, of four pixels each. A tap only counts for the two rows of outputs of its parity.
using Last = Geometry<3, 1, 1>;
constexpr int kLastShared = smem_bytes(kChannels, kChannels, 3, 1, 1);

__global__ void __launch_bounds__(kThreads, 2)
    to_texels(const Params p, std::uint32_t* const low, std::uint32_t* const high) {
  constexpr int kLd = kChannels + 8;
  extern __shared__ __align__(16) unsigned char raw[];
  auto* const s = reinterpret_cast<__half*>(raw);
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y0 = static_cast<int>(blockIdx.y) * Last::kTH, x0 = static_cast<int>(blockIdx.x) * kTW;
  load_nhwc<kChannels, 1, Last::kIR, Last::kIC>(s, p, 0, y0 - 1, x0 - 1);
  cp_async_wait_all();
  __syncthreads();
  Frag<Acc::kF32> acc[2][2];
#pragma unroll
  for (int f = 0; f < 2; ++f) {
    acc[f][0].clear();
    acc[f][1].clear();
  }
#pragma unroll
  for (int tap = 0; tap < 9; ++tap) {
    const int dy = tap / 3, dx = tap % 3;
    const uint4 w = __ldg(p.w + 32 * tap + lane);
#pragma unroll
    for (int f = 0; f < 2; ++f) {
      const int at = ((warp + dy) * Last::kIC + 16 * f + dx + (lane & 15)) * kLd + (lane >> 4) * 8;
      std::uint32_t a[4];
      ldmatrix4(a, smem_u32(s) + static_cast<std::uint32_t>(2 * at));
      if (dy < 2) acc[f][0].mma(a, w.x, w.y);
      if (dy > 0) acc[f][1].mma(a, w.z, w.w);
    }
  }
  __syncthreads();
  stage<kChannels, 1, Acc::kF32>(acc, s, p.bias, warp, lane);
  __syncthreads();
  const int y = y0 + warp, x = x0 + lane;
  if (y >= p.oh || x >= p.ow) return;
  const auto* v = reinterpret_cast<const __half2*>(s + (warp * kTW + lane) * kLd);
#pragma unroll
  for (int py = 0; py < 2; ++py) {
    const long at = (2L * y + py) * p.ow + x;  // in pairs of texels
    reinterpret_cast<uint2*>(low)[at] = make_uint2(signed_bits(v[4 * py]), signed_bits(v[4 * py + 2]));
    reinterpret_cast<uint2*>(high)[at] = make_uint2(signed_bits(v[4 * py + 1]), signed_bits(v[4 * py + 3]));
  }
}

// --- Launches ---

dim3 tiles_of(int rows, int height, int width) {
  return {static_cast<unsigned>((width + kTW - 1) / kTW), static_cast<unsigned>((height + rows - 1) / rows)};
}

class Loaded final : public Encoder {
 public:
  Loaded(int height, int width) : height_(height), width_(width) {}

  static bool takes(std::span<const RifeNativeConv> layers) {
    if (layers.size() != 4) return false;
    for (std::size_t i = 0; i < 4; ++i) {
      const RifeNativeConv& l = layers[i];
      const bool first = i == 0, last = i == 3;
      if (l.cin != (first ? 3 : kChannels) || l.cout != (last ? 4 : kChannels) || l.transposed != last ||
          l.stride != (first || last ? 2 : 1) || l.slope.empty() != last || !l.scale.empty())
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

  cudaError_t run(cudaStream_t stream, const void* image, const Frame& to, void* workspace) const override {
    auto* const ws = static_cast<std::byte*>(workspace);
    __half* const turn[2] = {reinterpret_cast<__half*>(ws), reinterpret_cast<__half*>(ws + tensor_bytes())};
    const int h = height_ / 2, w = width_ / 2;
    Params p = params(0, static_cast<const __half*>(image), turn[0]);
    p.ih = height_;
    p.iw = width_;
    p.in_plane = static_cast<long>(height_) * width_;
    from_image<<<tiles_of(First::kTH, h, w), kThreads, kFirstShared, stream>>>(p, to.texels[0]);
    constexpr int kRows = 2;  // per warp, of the common kernel
    const Launch middle = pick_for(Kind::kSame, kChannels, kChannels, kRows);
    for (int i = 1; i < 3; ++i)
      middle(tiles_of(kWarps * kRows, h, w), smem_bytes(kChannels, kChannels, 3, 1, kRows), stream,
             params(i, turn[i - 1], turn[i % 2]));
    to_texels<<<tiles_of(Last::kTH, h, w), kThreads, kLastShared, stream>>>(params(3, turn[0], nullptr),
                                                                            to.texels[1], to.texels[2]);
    return cudaGetLastError();
  }

 private:
  struct Layer {
    DeviceBuffer weights, bias, slope;
  };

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

  int height_, width_;
  std::array<Layer, 4> layers_;
};

}  // namespace

std::unique_ptr<Encoder> Encoder::create(std::span<const RifeNativeConv> layers, int height, int width,
                                         cudaStream_t stream, cudaError_t& error) {
  if (!Loaded::takes(layers) || height <= 0 || width <= 0 || height % 2 != 0 || width % 2 != 0) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto encoder = std::make_unique<Loaded>(height, width);
  error = encoder->load(layers, stream);
  return error == cudaSuccess ? std::move(encoder) : nullptr;
}

}  // namespace kirari::gpu::cuda::rife
