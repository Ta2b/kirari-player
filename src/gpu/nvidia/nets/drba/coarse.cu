// Blocks B0 and B1 of DistilDRBA v2 lite on CUDA (DrbaCoarseNative, net.h), at 1920 × 1088 / 4, planar
// X/Y ports like the glue around them. Reference: the blocks of the DistilDRBA ONNX graph, checked against
// the Vulkan engine by tests/unit/backend_cuda/drba_fused_test.cpp. Sections: Coarse network kernels; Native
// coarse network.
#include <array>
#include <cstddef>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/drba/net.h"
#include "gpu/nvidia/nets/rife/plan.h"

// --- Coarse network kernels ---

namespace kirari::gpu::cuda::drba_coarse_kernels {
namespace cn = kirari::gpu::cuda::conv_native;

inline constexpr int kConvTaps = 9;
inline constexpr int kChunk = 16;
inline constexpr int kWidth = 16;
inline constexpr int kHaloWidth = kWidth + 2;

template <int Channels>
inline constexpr int kPitch = Channels + 8;

__device__ __forceinline__ __half2 residual_pair(__half2 biased, __half2 old, float2 beta, float2 slope) {
  const auto v = __half22float2(biased);
  const __half2 scaled = __floats2half2_rn(v.x * beta.x, v.y * beta.y);
  const __half2 added = __hadd2(scaled, old);
  const auto f = cn::activate_pair(__half22float2(added), slope);
  return __floats2half2_rn(f.x, f.y);
}

template <int Channels, int Warps, int Rows>
constexpr int smem_bytes() {
  return (Warps * Rows + 2) * kHaloWidth * kPitch<Channels> * sizeof(__half);
}

template <int Channels, int Warps, int Rows>
__device__ __forceinline__ void load_halo(__half* tile, const cn::Params& p, int x0, int y0, int thread) {
  constexpr int halo_height = Warps * Rows + 2;
  constexpr int chunks = Channels / 8;
  constexpr int threads = Warps * 32;
  const auto base = cn::smem_u32(tile);
  for (int i = thread; i < halo_height * kHaloWidth * chunks; i += threads) {
    const int pixel = i / chunks, channel = (i % chunks) * 8;
    const int x = x0 + pixel % kHaloWidth - 1, y = y0 + pixel / kHaloWidth - 1;
    const bool valid = (x >= 0 && x < p.iw) && (y >= 0 && y < p.ih);
    const auto* source = valid ? p.in + (static_cast<long>(y) * p.iw + x) * p.in_ld + channel : p.in;
    cn::cp_async16(base + static_cast<std::uint32_t>((pixel * kPitch<Channels> + channel) * 2), source,
                   valid);
  }
  cn::cp_async_wait_all();
  __syncthreads();
}

template <int Channels, int CT, int Warps, int Rows, int TapUnroll = 1>
__global__ void __launch_bounds__(Warps * 32, 2)
    resident(cn::Params p, const float* scales, const float* slope) {
  static_assert(CT % 16 == 0 && Channels % CT == 0);
  constexpr int kInner = Channels / kChunk;
  constexpr int kNP = CT / 16;
  extern __shared__ __align__(16) unsigned char raw_smem[];
  auto* tile = reinterpret_cast<__half*>(raw_smem);
  const int thread = static_cast<int>(threadIdx.x), warp = thread / 32, lane = thread % 32;
  const int x0 = static_cast<int>(blockIdx.x) * kWidth, y0 = static_cast<int>(blockIdx.y) * (Warps * Rows);
  const int tile_id = static_cast<int>(blockIdx.z), channel0 = tile_id * CT;
  load_halo<Channels, Warps, Rows>(tile, p, x0, y0, thread);

  cn::Frag<cn::Acc::kF32> sums[Rows][CT / 8];
#pragma unroll
  for (int r = 0; r < Rows; ++r)
#pragma unroll
    for (int c = 0; c < CT / 8; ++c) sums[r][c].clear();

  const auto base = cn::smem_u32(tile) +
                    static_cast<std::uint32_t>(
                        (((warp * Rows * kHaloWidth + (lane & 15)) * kPitch<Channels>)+(lane >> 4) * 8) * 2);
  const auto* const weights = p.w + (tile_id * kConvTaps * kInner * kNP * 32) + lane;
  const auto fetch = [&](uint4(&values)[kNP], int q, int tap) {
#pragma unroll
    for (int n = 0; n < kNP; ++n) values[n] = __ldg(weights + ((tap * kInner + q) * kNP + n) * 32);
  };

  uint4 next[kNP];
  fetch(next, 0, 0);
  // Identical to conv_kernel<K16> for each output: slice K16, then the nine taps in row order.
#pragma unroll 1
  for (int q = 0; q < kInner; ++q) {
#pragma unroll TapUnroll
    for (int tap = 0; tap < kConvTaps; ++tap) {
      const int dy = tap / 3, dx = tap % 3;
      uint4 current[kNP];
#pragma unroll
      for (int n = 0; n < kNP; ++n) current[n] = next[n];
      if (tap + 1 < kConvTaps)
        fetch(next, q, tap + 1);
      else if (q + 1 < kInner)
        fetch(next, q + 1, 0);

#pragma unroll
      for (int row = 0; row < Rows; ++row) {
        std::uint32_t a[4];
        const auto offset =
            static_cast<std::uint32_t>((((row + dy) * kHaloWidth + dx) * kPitch<Channels> + q * kChunk) * 2);
        cn::ldmatrix4(a, base + offset);
#pragma unroll
        for (int n = 0; n < kNP; ++n) {
          sums[row][2 * n].mma(a, current[n].x, current[n].y);
          sums[row][2 * n + 1].mma(a, current[n].z, current[n].w);
        }
      }
    }
  }

  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int n = 0; n < CT / 8; ++n) {
    const int c = channel0 + n * 8 + t * 2;
    const auto bias = __ldg(reinterpret_cast<const float2*>(p.bias + c));
    const auto beta = __ldg(reinterpret_cast<const float2*>(scales + c));
    const auto relu = __ldg(reinterpret_cast<const float2*>(slope + c));
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
      const int local_y = warp * Rows + row;
      const int y = y0 + local_y;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int local_x = g + h * 8;
        const int x = x0 + local_x;
        if (x >= p.ow || y >= p.oh) continue;
        const auto skip = *reinterpret_cast<const __half2*>(
            tile + ((local_y + 1) * kHaloWidth + local_x + 1) * kPitch<Channels> + c);
        const auto sum = sums[row][n].pair(h);
        const auto biased = cn::to_half2(sum.x + bias.x, sum.y + bias.y);
        auto* out = reinterpret_cast<__half2*>(p.out + (static_cast<long>(y) * p.ow + x) * p.out_ld + c);
        *out = residual_pair(biased, skip, beta, relu);
      }
    }
  }
}

template <int Channels, int CT, int Warps, int Rows, int TapUnroll = 1>
void launch(cn::Params p, const float* beta, const float* slope, cudaStream_t stream) {
  constexpr int height = Warps * Rows;
  const dim3 grid((p.ow + kWidth - 1) / kWidth, (p.oh + height - 1) / height, Channels / CT);
  resident<Channels, CT, Warps, Rows, TapUnroll>
      <<<grid, Warps * 32, smem_bytes<Channels, Warps, Rows>(), stream>>>(p, beta, slope);
}

inline constexpr int kKc = 16, kCt = 32, kRows = 1, kPhaseRows = 2;
inline constexpr cn::Acc kAcc = cn::Acc::kF32;

// Eight contiguous halves are loaded after the tile's left halo.
template <int Width, int Height, int Channels, int Rows, int Columns>
__device__ __forceinline__ void load_entry_slice(__half* tile, const __half* input, int thread, int ty,
                                                 int tx, int q) {
  constexpr int kStride = 2, kLds = kKc + 8, kGroup = 8;
  constexpr int kVectors = (Columns - 1) / kGroup;
  constexpr int kInputPlane = Width * Height;
  static_assert((Columns - 1) % kGroup == 0 && Width % kGroup == 0);
  // After the left halo, the columns start from an aligned address.
  for (int i = thread; i < kKc * Rows * kVectors; i += cn::kThreads) {
    const int c = i / (Rows * kVectors);
    const int row = (i / kVectors) % Rows;
    const int column = i % kVectors * kGroup;
    const int y = ty * kStride - 1 + row, x = tx * kStride + column;
    const int channel = q * kKc + c;
    const bool valid = channel < Channels && y >= 0 && y < Height && x < Width;
    const auto* from = valid ? input + channel * kInputPlane + y * Width + x : input;
    const uint4 v = valid ? __ldg(reinterpret_cast<const uint4*>(from)) : make_uint4(0, 0, 0, 0);
    const std::uint32_t words[4]{v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < kGroup; ++j) {
      const int col = cn::smem_col<kStride, Columns>(column + j + 1);
      const auto bits = static_cast<std::uint16_t>(words[j / 2] >> (16 * (j & 1)));
      tile[(row * Columns + col) * kLds + c] = __ushort_as_half(bits);
    }
  }

  for (int i = thread; i < kKc * Rows; i += cn::kThreads) {
    const int row = i / kKc, c = i % kKc;
    const int y = ty * kStride - 1 + row, x = tx * kStride - 1;
    const int channel = q * kKc + c;
    const bool valid = channel < Channels && y >= 0 && y < Height && x >= 0;
    tile[row * Columns * kLds + c] =
        valid ? __ldg(input + channel * kInputPlane + y * Width + x) : __float2half(0.F);
  }
}

// The planar input loads eight halves at a time before the product.
template <int kInputWidth, int kInputHeight, int kInputChannels, int kEntryPitch, bool Warm = false>
__global__ void __launch_bounds__(cn::kThreads, 2) entry_grouped(cn::Params p, float4* cache = nullptr) {
  constexpr int kStride = 2, kKernel = 3;
  using G = cn::Geometry<kKernel, kStride, kRows>;

  extern __shared__ __align__(16) unsigned char raw[];
  auto* tile = reinterpret_cast<__half*>(raw);
  const int thread = static_cast<int>(threadIdx.x);
  const int warp = thread / 32, lane = thread % 32;
  const int ty = static_cast<int>(blockIdx.y) * G::kTH;
  const int tx = static_cast<int>(blockIdx.x) * cn::kTW;
  const int z = static_cast<int>(blockIdx.z);
  const auto* weights = p.w + z * 9 * (kEntryPitch / kKc) * (kCt / 16) * 32;

  constexpr bool kCache = kInputChannels == 58;
  constexpr int kFixedChunks = 3;
  constexpr int kFragments = kRows * 2 * (kCt / 8);
  static_assert(!Warm || kCache);
  float4* partial = nullptr;
  if constexpr (kCache) {
    const auto id = (static_cast<std::size_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    partial = cache + kFragments * id * cn::kThreads + thread;
  }
  cn::Frag<kAcc> sums[kRows * 2][kCt / 8];
#pragma unroll
  for (int f = 0; f < kRows * 2; ++f)
#pragma unroll
    for (int n = 0; n < kCt / 8; ++n) {
      auto& sums4 = sums[f][n].r;
      if constexpr (Warm) {
        const auto v = __ldg(partial + (f * (kCt / 8) + n) * cn::kThreads);
        sums4[0] = v.x;
        sums4[1] = v.y;
        sums4[2] = v.z;
        sums4[3] = v.w;
      } else {
        sums[f][n].clear();
      }
    }
  constexpr int kStart = Warm ? kFixedChunks : 0;
#pragma unroll 1
  for (int q = kStart; q < kEntryPitch / kKc; ++q) {
    if (q != kStart) __syncthreads();
    load_entry_slice<kInputWidth, kInputHeight, kInputChannels, G::kIR, G::kIC>(tile, p.in, thread, ty, tx,
                                                                                q);

    __syncthreads();
    cn::accumulate<kKc, kCt, kKernel, kStride, kRows, kAcc>(sums, tile, weights, q, kEntryPitch / kKc, 0, 9,
                                                            warp, lane);
    if constexpr (kCache && !Warm) {
      // The taps of slice 48–63 keep the remaining encodings and the time.
      if (q + 1 == kFixedChunks) {
#pragma unroll
        for (int f = 0; f < kRows * 2; ++f)
#pragma unroll
          for (int n = 0; n < kCt / 8; ++n) {
            const auto& a = sums[f][n].r;
            partial[(f * (kCt / 8) + n) * cn::kThreads] = make_float4(a[0], a[1], a[2], a[3]);
          }
      }
    }
  }
  __syncthreads();
  cn::stage<kCt, kRows, kAcc>(sums, tile, p.bias + z * kCt, warp, lane);
  __syncthreads();
  cn::store<kCt, kRows, cn::Out::kNhwc>(tile, p, ty, tx, 0, z * kCt);
}

// The four phases of the ConvTranspose keep the planar layout.
__global__ void __launch_bounds__(cn::kThreads, 2) project_planar(cn::Params p) {
  constexpr int kHeight = cn::kWarps * kPhaseRows;
  extern __shared__ __align__(16) unsigned char raw[];
  auto* const tile = reinterpret_cast<__half*>(raw);
  const int t = static_cast<int>(threadIdx.x);
  const int warp = t / 32, lane = t % 32;
  const int ty = static_cast<int>(blockIdx.y) * kHeight;
  const int tx = static_cast<int>(blockIdx.x) * cn::kTW;
  const int z = static_cast<int>(blockIdx.z);
  const int phase = z / p.tiles, n0 = z % p.tiles * kCt;
  cn::Frag<kAcc> sums[kPhaseRows * 2][kCt / 8];
  cn::conv_sums<kKc, kCt, 2, 1, kPhaseRows, cn::In::kNhwc, kAcc, false>(sums, tile, p, ty, tx, z, 0, warp,
                                                                        lane);
  __syncthreads();
  cn::stage<kCt, kPhaseRows, kAcc>(sums, tile, p.bias + z * kCt, warp, lane);
  __syncthreads();
  for (int i = t; i < kCt * kHeight * cn::kTW; i += cn::kThreads) {
    const int c = i / (kHeight * cn::kTW), q = i % (kHeight * cn::kTW);
    const int y = ty + q / cn::kTW, x = tx + q % cn::kTW;
    if (y >= p.oh || x >= p.ow || n0 + c >= p.out_ch) continue;
    const int pixel = (2 * y + (phase >> 1)) * (2 * p.ow) + 2 * x + (phase & 1);
    p.out[(n0 + c) * (4 * p.oh * p.ow) + pixel] = tile[q * (kCt + 8) + c];
  }
}

}  // namespace kirari::gpu::cuda::drba_coarse_kernels

// --- Native coarse network ---

namespace kirari::gpu::cuda {
namespace {

namespace cn = conv_native;
namespace coarse = drba_coarse_kernels;
using coarse::kAcc;
using coarse::kCt;
using coarse::kKc;
using coarse::kPhaseRows;
using coarse::kRows;
constexpr int kOutput = 52, kOutputPitch = 64;
constexpr int kLayers = 11;

struct Layer {
  DeviceBuffer weights, biases, slopes, scales;

  cudaError_t setup(RifeNativeConv recipe, cn::Kind kind, int cin, cudaStream_t stream) {
    const auto beta = std::move(recipe.scale);
    recipe.scale.clear();
    const auto dense = cn::dense_weights(recipe, kind, cin);
    const auto packed = cn::packed_weights(dense, kCt);
    auto result = weights.upload(packed.data(), packed.size() * sizeof(std::uint32_t), stream);
    if (result == cudaSuccess)
      result = biases.upload(dense.bias.data(), dense.bias.size() * sizeof(float), stream);
    if (result == cudaSuccess && !recipe.slope.empty())
      result = slopes.upload(recipe.slope.data(), recipe.slope.size() * sizeof(float), stream);
    if (result == cudaSuccess && !beta.empty())
      result = scales.upload(beta.data(), beta.size() * sizeof(float), stream);
    const auto synced = cudaStreamSynchronize(stream);
    return result == cudaSuccess ? synced : result;
  }

  cn::Params bind(const __half* input, __half* output, int ih, int iw, int h, int w, int cin, int cout,
                  int pitch) const {
    return {.in = input,
            .in_ld = cin,
            .ih = ih,
            .iw = iw,
            .out = output,
            .out_ld = pitch,
            .out_ch = cout,
            .oh = h,
            .ow = w,
            .w = weights.as<const uint4>(),
            .bias = biases.as<const float>(),
            .slope = slopes.as<const float>(),
            .cin = cin,
            .tiles = pitch / kCt};
  }
};

bool matches_layer(const RifeNativeConv& layer, int cin, int cout, bool transposed, bool residual,
                   int stride) {
  const auto count = static_cast<std::size_t>(cout);
  const auto taps = static_cast<std::size_t>(transposed ? 16 : 9);
  return layer.cin == cin && layer.cout == cout && layer.transposed == transposed && layer.stride == stride &&
         layer.weights.size() == taps * static_cast<std::size_t>(cin) * count && layer.bias.size() == count &&
         layer.scale.size() == (residual ? count : 0) && layer.slope.size() == (transposed ? 0 : count);
}

template <int Block>
class Native final : public DrbaCoarseNative {
 public:
  cudaError_t setup(std::span<const RifeNativeConv> recipe, cudaStream_t stream) {
    if (recipe.size() != layers_.size()) return cudaErrorInvalidValue;
    int device = 0;
    cudaDeviceProp properties{};
    if (auto error = cudaGetDevice(&device); error != cudaSuccess) return error;
    if (auto error = cudaGetDeviceProperties(&properties, device); error != cudaSuccess) return error;
    ada_60_sm_ = properties.major == 8 && properties.minor == 9 && properties.multiProcessorCount == 60;
    for (std::size_t i = 0; i < layers_.size(); ++i) {
      const bool first = i == 0, stride = i <= 1, last = i + 1 == layers_.size();
      const bool residual = !stride && !last;
      const int cin = first ? kInput : stride ? kMid : kChannels;
      const int cout = first ? kMid : last ? kOutput : kChannels;
      const auto& layer = recipe[i];
      if (!matches_layer(layer, cin, cout, last, residual, (stride || last) ? 2 : 1))
        return cudaErrorInvalidValue;
      const auto kind = last ? cn::Kind::kPhase : stride ? cn::Kind::kHalf : cn::Kind::kSame;
      if (const auto result = layers_[i].setup(layer, kind, first ? kInputPitch : cin, stream);
          result != cudaSuccess)
        return result;
    }
    if constexpr (Block == 0) {
      constexpr auto grid = tiles(kH / 2, kW / 2, kRows, kMid / kCt);
      const auto status =
          partial_.allocate(sizeof(float4) * grid.x * grid.y * grid.z * kRows * 2 * (kCt / 8) * cn::kThreads);
      if (status != cudaSuccess) return status;
    }
    return workspace_.allocate(sizeof(__half) * (kMidSize + 2 * kBodySize));
  }

  cudaError_t enqueue(cudaStream_t stream, const void* input, void* output, bool same_images) const override {
    auto* mid = workspace_.as<__half>();
    auto* state = mid + kMidSize;
    auto* next = state + kBodySize;
    constexpr int stride_smem = cn::smem_bytes(kKc, kCt, 3, 2, kRows);
    const auto first = layers_[0].bind(static_cast<const __half*>(input), mid, kH, kW, kH / 2, kW / 2,
                                       kInputPitch, kMid, kMid);
    constexpr auto grid = tiles(kH / 2, kW / 2, kRows, kMid / kCt);
    if constexpr (Block == 0) {
      if (same_images)
        coarse::entry_grouped<kW, kH, kInput, kInputPitch, true>
            <<<grid, cn::kThreads, stride_smem, stream>>>(first, partial_.as<float4>());
      else
        coarse::entry_grouped<kW, kH, kInput, kInputPitch>
            <<<grid, cn::kThreads, stride_smem, stream>>>(first, partial_.as<float4>());
    } else {
      coarse::entry_grouped<kW, kH, kInput, kInputPitch><<<grid, cn::kThreads, stride_smem, stream>>>(first);
    }
    if (const auto result = cudaGetLastError(); result != cudaSuccess) return result;
    const auto second =
        layers_[1].bind(mid, state, kH / 2, kW / 2, kH / 4, kW / 4, kMid, kChannels, kChannels);
    cn::conv_kernel<kKc, kCt, 3, 2, kRows, cn::In::kNhwc, cn::Out::kNhwc, kAcc>
        <<<tiles(kH / 4, kW / 4, kRows, kChannels / kCt), cn::kThreads, stride_smem, stream>>>(second);
    if (const auto result = cudaGetLastError(); result != cudaSuccess) return result;
    for (std::size_t i = 2; i + 1 < layers_.size(); ++i) {
      const auto& layer = layers_[i];
      const auto p = layer.bind(state, next, kH / 4, kW / 4, kH / 4, kW / 4, kChannels, kChannels, kChannels);
      const auto* scale = layer.scales.template as<const float>();
      const auto* slope = layer.slopes.template as<const float>();
      if (ada_60_sm_)
        coarse::launch<kChannels, kCt, 4, 1, 9>(p, scale, slope, stream);
      else
        coarse::launch<kChannels, kCt, 2, 1>(p, scale, slope, stream);
      if (const auto result = cudaGetLastError(); result != cudaSuccess) return result;
      std::swap(state, next);
    }
    const auto final = layers_.back().bind(state, static_cast<__half*>(output), kH / 4, kW / 4, kH / 4,
                                           kW / 4, kChannels, kOutput, kOutputPitch);
    constexpr int phase_smem = cn::smem_bytes(kKc, kCt, 2, 1, kPhaseRows);
    coarse::project_planar<<<tiles(kH / 4, kW / 4, kPhaseRows, 4 * kOutputPitch / kCt), cn::kThreads,
                             phase_smem, stream>>>(final);
    return cudaGetLastError();
  }

 private:
  static_assert(Block == 0 || Block == 1);
  static constexpr int kW = Block == 0 ? 120 : 240, kH = Block == 0 ? 68 : 136;
  static constexpr int kInput = Block == 0 ? 58 : 109;
  static constexpr int kInputPitch = (kInput + 15) / 16 * 16;
  static constexpr int kMid = Block == 0 ? 96 : 64, kChannels = 2 * kMid;
  static constexpr int kMidSize = kH / 2 * (kW / 2) * kMid, kBodySize = kH / 4 * (kW / 4) * kChannels;

  static constexpr dim3 tiles(int h, int w, int rows, int z) {
    const int height = rows * cn::kWarps;
    return dim3((w + cn::kTW - 1) / cn::kTW, (h + height - 1) / height, z);
  }

  std::array<Layer, kLayers> layers_;
  DeviceBuffer workspace_, partial_;
  bool ada_60_sm_ = false;
};

template <int Block>
std::unique_ptr<DrbaCoarseNative> create_native(std::span<const RifeNativeConv> recipe, cudaStream_t stream,
                                                cudaError_t& error) {
  auto native = std::make_unique<Native<Block>>();
  error = native->setup(recipe, stream);
  return error == cudaSuccess ? std::move(native) : nullptr;
}

}  // namespace

std::unique_ptr<DrbaCoarseNative> DrbaCoarseNative::create(int block, std::span<const RifeNativeConv> recipe,
                                                           cudaStream_t stream, cudaError_t& error) {
  switch (block) {
    case 0:
      return create_native<0>(recipe, stream, error);
    case 1:
      return create_native<1>(recipe, stream, error);
    default:
      error = cudaErrorInvalidValue;
      return {};
  }
}

}  // namespace kirari::gpu::cuda
