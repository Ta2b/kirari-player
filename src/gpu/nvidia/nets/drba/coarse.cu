// Blocks B0 and B1 of DistilDRBA v2 lite on CUDA (DrbaCoarseNative, net.h), at 1920 × 1088 / 4, planar
// X/Y ports like the glue around them. Reference: the blocks of the DistilDRBA ONNX graph, checked against
// the Vulkan engine by tests/unit/backend_cuda/drba_fused_test.cpp. Sections: Coarse network kernels; Native
// coarse network.
#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <utility>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "gpu/nvidia/nets/drba/net.h"
#include "gpu/nvidia/nets/rife/plan.h"

// --- Coarse network kernels ---

namespace kirari::gpu::cuda::drba_coarse_kernels {
namespace cn = kirari::gpu::cuda::conv_native;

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
  cn::conv_sums<kKc, kCt, 2, 1, kPhaseRows, cn::In::kNhwc, kAcc>(sums, tile, p, ty, tx, z, 0, warp, lane);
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
  DeviceBuffer weights, biases, slopes;

  cudaError_t setup(const RifeNativeConv& recipe, cn::Kind kind, int cin, cudaStream_t stream) {
    const auto dense = cn::dense_weights(recipe, kind, cin);
    const auto packed = cn::packed_weights(dense, kCt);
    auto result = weights.upload(packed.data(), packed.size() * sizeof(std::uint32_t), stream);
    if (result == cudaSuccess)
      result = biases.upload(dense.bias.data(), dense.bias.size() * sizeof(float), stream);
    if (result == cudaSuccess && !recipe.slope.empty())
      result = slopes.upload(recipe.slope.data(), recipe.slope.size() * sizeof(float), stream);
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
    if (recipe.size() != kLayers) return cudaErrorInvalidValue;
    const auto residuals = recipe.subspan(2, kLayers - 3);
    const auto expected = [](const RifeNativeConv& layer) {
      return matches_layer(layer, kChannels, kChannels, false, true, 1);
    };
    if (!matches_layer(recipe[0], kInput, kMid, false, false, 2) ||
        !matches_layer(recipe[1], kMid, kChannels, false, false, 2) ||
        !std::ranges::all_of(residuals, expected) ||
        !matches_layer(recipe.back(), kChannels, kOutput, true, false, 2))
      return cudaErrorInvalidValue;
    auto status = first_.setup(recipe[0], cn::Kind::kHalf, kInputPitch, stream);
    if (status == cudaSuccess) status = second_.setup(recipe[1], cn::Kind::kHalf, kMid, stream);
    if (status == cudaSuccess) chain_ = residual::Chain::create(residuals, kH / 4, kW / 4, stream, status);
    if (status == cudaSuccess) status = last_.setup(recipe.back(), cn::Kind::kPhase, kChannels, stream);
    if (status != cudaSuccess) return status;
    if constexpr (Block == 0) {
      constexpr auto grid = tiles(kH / 2, kW / 2, kRows, kMid / kCt);
      status =
          partial_.allocate(sizeof(float4) * grid.x * grid.y * grid.z * kRows * 2 * (kCt / 8) * cn::kThreads);
    }
    if (status == cudaSuccess) status = mid_.allocate(sizeof(__half) * (kH / 2) * (kW / 2) * kMid);
    return status == cudaSuccess ? cudaStreamSynchronize(stream) : status;
  }

  cudaError_t enqueue(cudaStream_t stream, const void* input, void* output, bool same_images) const override {
    auto* const mid = mid_.as<__half>();
    constexpr int stride_smem = cn::smem_bytes(kKc, kCt, 3, 2, kRows);
    const auto first =
        first_.bind(static_cast<const __half*>(input), mid, kH, kW, kH / 2, kW / 2, kInputPitch, kMid, kMid);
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
    auto second =
        second_.bind(mid, chain_->input(), kH / 2, kW / 2, kH / 4, kW / 4, kMid, kChannels, kChannels);
    second.out_gap = chain_->gap();
    cn::conv_kernel<kKc, kCt, 3, 2, kRows, cn::In::kNhwc, cn::Out::kNhwc, kAcc>
        <<<tiles(kH / 4, kW / 4, kRows, kChannels / kCt), cn::kThreads, stride_smem, stream>>>(second);
    if (const auto result = cudaGetLastError(); result != cudaSuccess) return result;
    if (const auto result = chain_->run(stream); result != cudaSuccess) return result;
    auto last = last_.bind(chain_->output(), static_cast<__half*>(output), kH / 4, kW / 4, kH / 4, kW / 4,
                           kChannels, kOutput, kOutputPitch);
    last.in_gap = chain_->gap();
    constexpr int phase_smem = cn::smem_bytes(kKc, kCt, 2, 1, kPhaseRows);
    coarse::project_planar<<<tiles(kH / 4, kW / 4, kPhaseRows, 4 * kOutputPitch / kCt), cn::kThreads,
                             phase_smem, stream>>>(last);
    return cudaGetLastError();
  }

 private:
  static_assert(Block == 0 || Block == 1);
  static constexpr int kW = Block == 0 ? 120 : 240, kH = Block == 0 ? 68 : 136;
  static constexpr int kInput = Block == 0 ? 58 : 109;
  static constexpr int kInputPitch = (kInput + 15) / 16 * 16;
  static constexpr int kMid = Block == 0 ? 96 : 64, kChannels = 2 * kMid;

  static constexpr dim3 tiles(int h, int w, int rows, int z) {
    const int height = rows * cn::kWarps;
    return dim3((w + cn::kTW - 1) / cn::kTW, (h + height - 1) / height, z);
  }

  Layer first_, second_, last_;
  std::unique_ptr<residual::Chain> chain_;  // the eight layers between second_ and last_
  DeviceBuffer mid_, partial_;              // what first_ leaves, what it keeps from an instant to the next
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
