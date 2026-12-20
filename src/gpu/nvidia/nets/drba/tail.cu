#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/drba/net.h"
#include "gpu/nvidia/nets/drba/tail.cuh"
#include "gpu/nvidia/nets/rife/plan.h"
#include "gpu/nvidia/tuned_device.h"

namespace kirari::gpu::cuda {
namespace {

namespace rn = rife_native;  // RIFE's layer (nets/rife/plan.h)
constexpr int kWidth = 120;
constexpr int kHeight = 68;
constexpr int kChannels = 96;
constexpr int kPackedInput = 112;
constexpr int kMidChannels = 48;
constexpr int kFlowAndMask = 20;
constexpr int kFixedChannels = 48;
constexpr int kPlanarChannels = 56;
constexpr std::size_t kMiddleBytes = 4U * kWidth * kHeight * kMidChannels * sizeof(__half);
constexpr std::size_t kStateBytes = kWidth * kHeight * kChannels * sizeof(__half);
constexpr std::size_t kCacheOffset = kMiddleBytes + 2U * kStateBytes;

// The fixed planes stay at the encoder's output. Channels 56 to 111, from the glue, stay grouped per pixel.
template <class G>
__device__ __forceinline__ void load_planar_x2(__half* tile, rn::Params p, const __half* planar, int q,
                                               int y0, int x0) {
  constexpr int kLds = drba_hot::input_pitch<false>;
  const int channels = q == kPlanarChannels / 16 ? kPlanarChannels % 16 : 16;
  drba_hot::load_x2_planes<false>(tile, planar, p.iw, p.ih, channels, q, x0, y0);
  if (q != kPlanarChannels / 16) return;
  const auto base = rn::smem_u32(tile);
  for (int i = static_cast<int>(threadIdx.x); i < G::kIR * G::kIC; i += rn::kThreads) {
    const int r = i / G::kIC, col = i % G::kIC, x = x0 + col - 1, y = y0 + r;
    const bool valid = y >= 0 && y < p.ih && x >= 0 && x < p.iw;
    const auto* source = valid ? p.in + (y * p.iw + x) * p.in_ld + kPlanarChannels : p.in;
    const int at = (r * G::kIC + rn::smem_col<2, G::kIC>(col)) * kLds + kPlanarChannels % 16;
    rn::cp_async16(base + static_cast<std::uint32_t>(at * 2), source, valid);
  }
}

// The first layer sums the 48 fixed channels first. Saving its FP32 fragments before the moving taps allows
// the same MMA sequence to be resumed, with the same rounding. The cache only needs to be read back if the
// engine has already kept the pair's images.
template <bool Reuse, bool Planar = false>
__global__ void __launch_bounds__(rn::kThreads, 2)
    conv_with_cache(rn::Params p, float4* cache, const __half* planar = nullptr) {
  constexpr int Kc = 16, CT = 48, Rows = 1, S = 2, KH = 3;
  using Geometry = rn::Geometry<KH, S, Rows>;
  extern __shared__ __align__(16) unsigned char raw[];
  auto* const tile = reinterpret_cast<__half*>(raw);
  const int thread = static_cast<int>(threadIdx.x), warp = thread / 32, lane = thread % 32;
  const int ty = static_cast<int>(blockIdx.y) * Geometry::kTH, tx = static_cast<int>(blockIdx.x) * rn::kTW;
  const int z = static_cast<int>(blockIdx.z);
  const int kcs = p.cin / 16;
  const auto* weights = p.w + static_cast<long>(z) * KH * KH * kcs * (CT / 16) * 32;
  const auto block = (static_cast<std::size_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  auto* const partial = cache + (12 * block * rn::kThreads) + thread;
  rn::Frag<rn::Acc::kF32> acc[2][6];
#pragma unroll
  for (int f = 0; f < 2; ++f) {
#pragma unroll
    for (int n = 0; n < 6; ++n) {
      if constexpr (!Reuse) {
        acc[f][n].clear();
      } else {
        const auto a = __ldg(partial + (6 * f + n) * rn::kThreads);
        acc[f][n].r[0] = a.x;
        acc[f][n].r[1] = a.y;
        acc[f][n].r[2] = a.z;
        acc[f][n].r[3] = a.w;
      }
    }
  }
  constexpr int kFixedChunks = kFixedChannels / Kc;
  const int begin = Reuse ? kFixedChunks : 0;
#pragma unroll 1
  for (int q = begin; q < kcs; ++q) {
    if (q != begin) __syncthreads();
    if (Planar && q <= kPlanarChannels / Kc)
      load_planar_x2<Geometry>(tile, p, planar, q, ty * S - 1, tx * S);
    else
      rn::load_nhwc<Kc, S, Geometry::kIR, Geometry::kIC, false>(tile, p, q * Kc, ty * S - 1, tx * S - 1);
    rn::cp_async_wait_all();
    __syncthreads();
    rn::accumulate<Kc, CT, KH, S, Rows, rn::Acc::kF32, false>(acc, tile, weights, q, kcs, 0, 9, warp, lane);
    if constexpr (!Reuse) {
      if (q + 1 == kFixedChunks) {
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
          for (int n = 0; n < 6; ++n) {
            const auto& a = acc[f][n].r;
            partial[(6 * f + n) * rn::kThreads] = make_float4(a[0], a[1], a[2], a[3]);
          }
      }
    }
  }
  __syncthreads();
  rn::stage<CT, Rows, rn::Acc::kF32>(acc, tile, p.bias + z * CT, warp, lane);
  __syncthreads();
  rn::store<CT, Rows, rn::Out::kNhwc>(tile, p, ty, tx, 0, z * CT);
}

template <class T>
cudaError_t upload_sync(DeviceBuffer& buffer, const std::vector<T>& values, cudaStream_t stream) {
  const auto status = buffer.upload(values.data(), values.size() * sizeof(T), stream);
  return status == cudaSuccess ? cudaStreamSynchronize(stream) : status;
}

struct Boundary {
  rn::Layer layer;
  cudaError_t prepare(const RifeNativeConv& description, cudaStream_t stream, int height, int width,
                      int in_pitch, int out_pitch) {
    auto conv = description;
    if (conv.transposed) {
      // DepthToSpace only supplies the four flows and the mask to the final warp.
      conv.cout = kFlowAndMask;
      conv.weights.resize(static_cast<std::size_t>(conv.cout) * 16U * static_cast<std::size_t>(conv.cin));
      conv.bias.resize(static_cast<std::size_t>(conv.cout));
    }
    layer.kind = conv.transposed ? rn::Kind::kPhase : rn::Kind::kHalf;
    layer.ih = height;
    layer.iw = width;
    layer.in_ld = in_pitch;
    layer.out_ch = conv.cout;
    layer.out_ld = out_pitch;
    layer.cin = (conv.cin + 15) / 16 * 16;
    layer.oh = conv.transposed ? height : height / 2;
    layer.ow = conv.transposed ? width : width / 2;
    const auto dense = rn::dense_weights(conv, layer.kind, layer.cin);
    const int ct = conv.transposed ? 32 : 48;
    const int rows = conv.transposed ? 2 : 1;
    layer.sums = ConvSums::kF32;
    layer.phases = dense.phases;
    layer.cout = dense.cout;
    layer.tiles = dense.cout / ct;
    layer.grid = dim3(static_cast<unsigned>((layer.ow + rn::kTW - 1) / rn::kTW),
                      static_cast<unsigned>((layer.oh + rn::kWarps * rows - 1) / (rn::kWarps * rows)),
                      static_cast<unsigned>(dense.phases * layer.tiles));
    layer.smem = rn::smem_bytes(16, ct, rn::kernel_size(layer.kind), rn::stride_of(layer.kind), rows);
    if (conv.transposed) layer.launch = rn::pick_for(layer.sums, layer.kind, 16, ct, rows);
    const auto packed = rn::packed_weights(dense, ct);
    const auto slopes = conv.slope;
    if (auto result = upload_sync(layer.w, packed, stream); result != cudaSuccess) return result;
    if (auto result = upload_sync(layer.bias, dense.bias, stream); result != cudaSuccess) return result;
    if (!slopes.empty()) {
      if (auto result = upload_sync(layer.slope, slopes, stream); result != cudaSuccess) return result;
    }
    return cudaSuccess;
  }

  rn::Params params(const __half* input, __half* output) const {
    return {.in = input,
            .in_ld = layer.in_ld,
            .ih = layer.ih,
            .iw = layer.iw,
            .out = output,
            .out_ld = layer.out_ld,
            .out_ch = layer.out_ch,
            .oh = layer.oh,
            .ow = layer.ow,
            .w = layer.w.as<const uint4>(),
            .bias = layer.bias.as<const float>(),
            .slope = layer.slope.as<const float>(),
            .cin = layer.cin,
            .tiles = layer.tiles};
  }
};

struct Residual {
  DeviceBuffer weights, bias, scale;
};

bool compatible_recipe(std::span<const RifeNativeConv> layers) {
  return layers.size() == 11 && layers.front().cin == 109 && layers.front().cout == kMidChannels &&
         layers[1].cin == kMidChannels && layers[1].cout == kChannels && layers.back().cin == kChannels &&
         layers.back().cout == 52 && layers.back().transposed && !layers.front().transposed &&
         !layers[1].transposed && layers.front().stride == 2 && layers[1].stride == 2;
}

class Native final : public DrbaTailNative {
 public:
  cudaError_t setup(std::span<const RifeNativeConv> layers, cudaStream_t stream, bool float_sums) {
    if (!compatible_recipe(layers)) return cudaErrorInvalidValue;
    float_sums_ = float_sums;
    tuned_ = tuned_device();
    const std::vector<float> slopes(static_cast<std::size_t>(kChannels), 0.2F);
    if (auto status = upload_sync(slopes_, slopes, stream); status != cudaSuccess) return status;
    if (auto status =
            boundary_[0].prepare(layers[0], stream, 4 * kHeight, 4 * kWidth, kPackedInput, kMidChannels);
        status != cudaSuccess)
      return status;
    if (auto status =
            boundary_[1].prepare(layers[1], stream, 2 * kHeight, 2 * kWidth, kMidChannels, kChannels);
        status != cudaSuccess)
      return status;
    if (auto status = boundary_[2].prepare(layers.back(), stream, kHeight, kWidth, kChannels, kOutputPitch);
        status != cudaSuccess)
      return status;
    for (std::size_t i = 0; i < residuals_.size(); ++i) {
      const auto& layer = layers[i + 2];
      // The kernels apply a LeakyReLU of 0.2 to all eight (slopes_): a model with other slopes, or with other
      // weight and bias sizes, goes to the common engine (DrbaFusedEngine::load_cuda). The margin admits a
      // slope stored in FP16 (0.19995).
      const auto leaky = [](float slope) { return std::fabs(slope - 0.2F) <= 1e-3F; };
      if (layer.cin != kChannels || layer.cout != kChannels || layer.stride != 1 || layer.transposed ||
          layer.scale.size() != kChannels ||
          layer.weights.size() != static_cast<std::size_t>(9 * kChannels * kChannels) ||
          layer.bias.size() != kChannels || layer.slope.size() != kChannels ||
          !std::all_of(layer.slope.begin(), layer.slope.end(), leaky))
        return cudaErrorInvalidValue;
      auto& gpu = residuals_[i];
      auto unscaled = layer;
      unscaled.scale.clear();  // keep the FP16 rounding before the residual multiplication
      const auto dense = rn::dense_weights(unscaled, rn::Kind::kSame, kChannels);
      const auto packed = drba_tail_wino::pack(dense);
      if (auto status = upload_sync(gpu.weights, packed, stream); status != cudaSuccess) return status;
      if (auto status = upload_sync(gpu.bias, dense.bias, stream); status != cudaSuccess) return status;
      if (auto status = upload_sync(gpu.scale, layer.scale, stream); status != cudaSuccess) return status;
    }
    const auto bytes = workspace_bytes();
    if (auto status = workspace_.allocate(bytes); status != cudaSuccess) return status;
    if (!tuned_) return cudaSuccess;
    // The narrow grid does not compute the fragments outside the image. The wide fallback may read those
    // locations without producing a pixel from them.
    if (auto status =
            cudaMemsetAsync(workspace_.as<std::byte>() + kCacheOffset, 0, bytes - kCacheOffset, stream);
        status != cudaSuccess)
      return status;
    return cudaStreamSynchronize(stream);
  }

  std::size_t workspace_bytes() const {
    const dim3 grid = boundary_[0].layer.grid;
    return kCacheOffset +
           static_cast<std::size_t>(grid.x) * grid.y * grid.z * rn::kThreads * 12U * sizeof(float4);
  }

  cudaError_t enqueue(cudaStream_t stream, const void* input, void* output, bool reuse,
                      const DrbaGlueParams* glue, bool compact_tile, const void* planar) const override {
    auto* const base = workspace_.as<std::byte>();
    auto* const mid = reinterpret_cast<__half*>(base);
    auto* state = reinterpret_cast<__half*>(base + kMiddleBytes);
    auto* next = reinterpret_cast<__half*>(base + kMiddleBytes + kStateBytes);
    auto* const cache = reinterpret_cast<float4*>(base + kCacheOffset);
    const auto& first = boundary_[0];
    const auto& second = boundary_[1];
    const auto entry = first.params(static_cast<const __half*>(input), mid);
    if (glue != nullptr) {
      if ((!reuse && !compact_tile) || glue->width != entry.iw || glue->height != entry.ih ||
          glue->x == nullptr || glue->y == nullptr || glue->pair01 == nullptr)
        return cudaErrorInvalidValue;
      const bool narrow = tuned_ && compact_tile && glue->full_width == 1920 && glue->full_height == 1088;
      if (narrow) {
        constexpr int tile = drba_hot::kNarrowWidth;
        constexpr int smem = drba_hot::kFusedSmem<true, tile>;
        const dim3 grid((entry.ow + tile - 1) / tile, first.layer.grid.y);
        if (reuse)
          drba_hot::conv_glue<true, false, tile><<<grid, rn::kThreads, smem, stream>>>(entry, *glue, cache);
        else
          drba_hot::conv_glue<true, true, tile><<<grid, rn::kThreads, smem, stream>>>(entry, *glue, cache);
      } else if (!reuse)
        drba_hot::conv_glue<true, true>
            <<<first.layer.grid, rn::kThreads, drba_hot::kFusedSmem<true>, stream>>>(entry, *glue, cache);
      else if (compact_tile)
        drba_hot::conv_glue<true>
            <<<first.layer.grid, rn::kThreads, drba_hot::kFusedSmem<true>, stream>>>(entry, *glue, cache);
      else
        drba_hot::conv_glue<false>
            <<<first.layer.grid, rn::kThreads, drba_hot::kFusedSmem<false>, stream>>>(entry, *glue, cache);
      if (auto result = cudaGetLastError(); result != cudaSuccess) return result;
    } else if (planar != nullptr) {
      const auto* planes = static_cast<const __half*>(planar);
      if (reuse)
        conv_with_cache<true, true>
            <<<first.layer.grid, rn::kThreads, first.layer.smem, stream>>>(entry, cache, planes);
      else
        conv_with_cache<false, true>
            <<<first.layer.grid, rn::kThreads, first.layer.smem, stream>>>(entry, cache, planes);
    } else if (reuse)
      conv_with_cache<true><<<first.layer.grid, rn::kThreads, first.layer.smem, stream>>>(entry, cache);
    else
      conv_with_cache<false><<<first.layer.grid, rn::kThreads, first.layer.smem, stream>>>(entry, cache);
    rn::conv_kernel<16, 48, 3, 2, 1, rn::In::kNhwc, rn::Out::kNhwc, rn::Acc::kF32>
        <<<second.layer.grid, rn::kThreads, second.layer.smem, stream>>>(second.params(mid, state));
    using Tile = drba_tail_wino::Tile<kChannels, 16, kChannels>;
    const dim3 grid((kWidth + 15) / 16, (kHeight + Tile::kHeight - 1) / Tile::kHeight);
    for (const auto& layer : residuals_) {
      const rn::Params params{.in = state,
                              .in_ld = kChannels,
                              .ih = kHeight,
                              .iw = kWidth,
                              .out = next,
                              .out_ld = kChannels,
                              .out_ch = kChannels,
                              .oh = kHeight,
                              .ow = kWidth,
                              .w = layer.weights.as<const uint4>(),
                              .bias = layer.bias.as<const float>(),
                              .slope = slopes_.as<const float>(),
                              .skip = state,
                              .skip_ld = kChannels,
                              .cin = kChannels};
      drba_tail_wino::launch<kChannels, 16, kChannels>(grid, Tile::kBytes, stream, params,
                                                       layer.scale.as<const float>(), float_sums_);
      std::swap(state, next);
    }
    const auto& projection = boundary_[2];
    const auto params = projection.params(state, static_cast<__half*>(output));
    if (tuned_)
      drba_tail_projection::launch(params, stream);
    else
      projection.layer.launch(projection.layer.grid, projection.layer.smem, stream, params);
    return cudaGetLastError();
  }

 private:
  std::array<Boundary, 3> boundary_;
  std::array<Residual, 8> residuals_;
  bool float_sums_ = false;  // the eight residual Winograd Convs in f32 sums (strict precision)
  DeviceBuffer slopes_;
  DeviceBuffer workspace_;
  bool tuned_ = false;
};

}  // namespace

std::unique_ptr<DrbaTailNative> DrbaTailNative::create(std::span<const RifeNativeConv> layers,
                                                       cudaStream_t stream, cudaError_t& error,
                                                       bool float_sums) {
  auto native = std::make_unique<Native>();
  error = native->setup(layers, stream, float_sums);
  if (error != cudaSuccess) return {};
  return native;
}

}  // namespace kirari::gpu::cuda
