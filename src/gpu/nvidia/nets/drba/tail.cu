// The last block of DistilDRBA v2 lite at 1920 × 1088 on CUDA (DrbaTailNative, net.h): its two strided
// Convs, the eight residual Convs at 96 channels and the transposed projection, the first Conv fed by the X2
// glue on the measurement card. Reference: the last block of the DistilDRBA ONNX graph
// (tests/unit/backend_cuda/drba_fused_test.cpp, drba_native_kernel_test.cpp).
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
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
constexpr std::size_t kMiddleBytes = 4U * kWidth * kHeight * kMidChannels * sizeof(__half);
constexpr std::size_t kStateBytes = kWidth * kHeight * kChannels * sizeof(__half);
constexpr std::size_t kCacheOffset = kMiddleBytes + 2U * kStateBytes;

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

bool compatible_recipe(std::span<const RifeNativeConv> layers) {
  return layers.size() == 11 && layers.front().cin == 109 && layers.front().cout == kMidChannels &&
         layers[1].cin == kMidChannels && layers[1].cout == kChannels && layers.back().cin == kChannels &&
         layers.back().cout == 52 && layers.back().transposed && !layers.front().transposed &&
         !layers[1].transposed && layers.front().stride == 2 && layers[1].stride == 2;
}

// One of the eight residual 96 → 96 Convs of block 2 (Conv, Mul β, Add, LeakyReLU): the shared direct kernel
// in f32 sums, β folded into the weights as in every native ResConv (kernels/conv/weights.cu), the model's
// own slopes. A model of other sizes goes to the common engine (DrbaFusedEngine::load_cuda).
cudaError_t prepare_residual(rn::Layer& layer, const RifeNativeConv& conv, cudaStream_t stream) {
  if (conv.cin != kChannels || conv.cout != kChannels || conv.stride != 1 || conv.transposed ||
      conv.scale.size() != kChannels ||
      conv.weights.size() != static_cast<std::size_t>(9 * kChannels * kChannels) ||
      conv.bias.size() != kChannels || conv.slope.size() != kChannels)
    return cudaErrorInvalidValue;
  layer.kind = rn::Kind::kSame;
  layer.sums = ConvSums::kF32;
  layer.ih = layer.oh = kHeight;
  layer.iw = layer.ow = kWidth;
  layer.in_ld = layer.out_ld = layer.out_ch = layer.cin = layer.cout = kChannels;
  layer.residual = true;
  layer.activation = true;
  if (!rn::shape(layer, rn::Config{.kc = 32, .ct = 32, .rows = 2})) return cudaErrorInvalidValue;
  const auto dense = rn::dense_weights(conv, layer.kind, kChannels);
  if (auto status = upload_sync(layer.w, rn::packed_weights(dense, layer.cfg.ct), stream);
      status != cudaSuccess)
    return status;
  if (auto status = upload_sync(layer.bias, dense.bias, stream); status != cudaSuccess) return status;
  return upload_sync(layer.slope, conv.slope, stream);
}

class Native final : public DrbaTailNative {
 public:
  cudaError_t setup(std::span<const RifeNativeConv> layers, cudaStream_t stream) {
    // reserved path: drba_tail_grid. The glue fused into the first Conv exists on the measurement card only.
    if (!compatible_recipe(layers) || !tuned_device()) return cudaErrorInvalidValue;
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
      if (auto status = prepare_residual(residuals_[i], layers[i + 2], stream); status != cudaSuccess)
        return status;
    }
    const auto bytes = workspace_bytes();
    if (auto status = workspace_.allocate(bytes); status != cudaSuccess) return status;
    // The narrow grid does not compute the fragments outside the image: the cache starts at zero there.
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

  cudaError_t enqueue(cudaStream_t stream, void* output, bool reuse,
                      const DrbaGlueParams& glue) const override {
    auto* const base = workspace_.as<std::byte>();
    auto* const mid = reinterpret_cast<__half*>(base);
    auto* state = reinterpret_cast<__half*>(base + kMiddleBytes);
    auto* next = reinterpret_cast<__half*>(base + kMiddleBytes + kStateBytes);
    auto* const cache = reinterpret_cast<float4*>(base + kCacheOffset);
    const auto& first = boundary_[0];
    const auto& second = boundary_[1];
    // The glue computes the first Conv's input tile: p.in is not read.
    const auto entry = first.params(nullptr, mid);
    if (glue.full_width != 1920 || glue.full_height != 1088 || glue.width != entry.iw ||
        glue.height != entry.ih || glue.x == nullptr || glue.y == nullptr || glue.pair01 == nullptr)
      return cudaErrorInvalidValue;
    constexpr int tile = drba_hot::kNarrowWidth;
    const dim3 grid((entry.ow + tile - 1) / tile, first.layer.grid.y);
    if (reuse)
      drba_hot::conv_glue<false><<<grid, rn::kThreads, drba_hot::kFusedSmem, stream>>>(entry, glue, cache);
    else
      drba_hot::conv_glue<true><<<grid, rn::kThreads, drba_hot::kFusedSmem, stream>>>(entry, glue, cache);
    if (auto result = cudaGetLastError(); result != cudaSuccess) return result;
    rn::conv_kernel<16, 48, 3, 2, 1, rn::In::kNhwc, rn::Out::kNhwc, rn::Acc::kF32>
        <<<second.layer.grid, rn::kThreads, second.layer.smem, stream>>>(second.params(mid, state));
    for (const auto& layer : residuals_) {
      layer.launch(layer.grid, layer.smem, stream,
                   rn::params(layer, state, next, nullptr, layer.w.as<const void>()));
      std::swap(state, next);
    }
    const auto& projection = boundary_[2];
    drba_tail_projection::launch(projection.params(state, static_cast<__half*>(output)), stream);
    return cudaGetLastError();
  }

 private:
  std::array<Boundary, 3> boundary_;
  std::array<rn::Layer, 8> residuals_;
  DeviceBuffer workspace_;
};

}  // namespace

std::unique_ptr<DrbaTailNative> DrbaTailNative::create(std::span<const RifeNativeConv> layers,
                                                       cudaStream_t stream, cudaError_t& error) {
  auto native = std::make_unique<Native>();
  error = native->setup(layers, stream);
  if (error != cudaSuccess) return {};
  return native;
}

}  // namespace kirari::gpu::cuda
