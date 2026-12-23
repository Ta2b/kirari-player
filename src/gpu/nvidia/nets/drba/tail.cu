// The last block of DistilDRBA v2 lite at 1920 × 1088 on CUDA (DrbaTailNative, net.h): its two strided
// Convs, the eight residual Convs at 96 channels and the transposed projection, the first Conv fed by the X2
// glue. Reference: the last block of the DistilDRBA ONNX graph (tests/unit/backend_cuda/drba_fused_test.cpp,
// drba_native_kernel_test.cpp).
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "gpu/nvidia/nets/drba/net.h"
#include "gpu/nvidia/nets/drba/tail.cuh"
#include "gpu/nvidia/nets/rife/plan.h"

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

// One of the eight residual 96 → 96 Convs of block 2 (Conv, Mul β, Add, LeakyReLU). A model of other sizes
// goes to the common engine (DrbaFusedEngine::load_cuda).
bool matches_residual(const RifeNativeConv& conv) {
  return conv.cin == kChannels && residual::takes(conv) &&
         conv.weights.size() == static_cast<std::size_t>(9 * kChannels * kChannels) &&
         conv.bias.size() == kChannels;
}

class Native final : public DrbaTailNative {
 public:
  cudaError_t setup(std::span<const RifeNativeConv> layers, cudaStream_t stream) {
    if (!compatible_recipe(layers)) return cudaErrorInvalidValue;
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
    const auto residuals = layers.subspan(2, layers.size() - 3);
    if (!std::ranges::all_of(residuals, matches_residual)) return cudaErrorInvalidValue;
    cudaError_t created = cudaSuccess;
    chain_ = residual::Chain::create(residuals, kHeight, kWidth, stream, created);
    if (!chain_) return created;
    // The output of the first Conv, then its cache.
    if (auto status = workspace_.allocate(kMiddleBytes + cache_bytes()); status != cudaSuccess) return status;
    // The narrow grid does not compute the fragments outside the image: the cache starts at zero there.
    if (auto status = cudaMemsetAsync(workspace_.as<std::byte>() + kMiddleBytes, 0, cache_bytes(), stream);
        status != cudaSuccess)
      return status;
    return cudaStreamSynchronize(stream);
  }

  std::size_t cache_bytes() const {
    const dim3 grid = boundary_[0].layer.grid;
    return static_cast<std::size_t>(grid.x) * grid.y * grid.z * rn::kThreads * 12U * sizeof(float4);
  }

  cudaError_t enqueue(cudaStream_t stream, void* output, bool reuse,
                      const DrbaGlueParams& glue) const override {
    auto* const base = workspace_.as<std::byte>();
    auto* const mid = reinterpret_cast<__half*>(base);
    auto* const cache = reinterpret_cast<float4*>(base + kMiddleBytes);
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
    auto reduction = second.params(mid, chain_->input());
    reduction.out_gap = chain_->gap();
    rn::conv_kernel<16, 48, 3, 2, 1, rn::In::kNhwc, rn::Out::kNhwc, rn::Acc::kF32>
        <<<second.layer.grid, rn::kThreads, second.layer.smem, stream>>>(reduction);
    if (auto result = cudaGetLastError(); result != cudaSuccess) return result;
    if (auto result = chain_->run(stream); result != cudaSuccess) return result;
    auto projection = boundary_[2].params(chain_->output(), static_cast<__half*>(output));
    projection.in_gap = chain_->gap();
    drba_tail_projection::launch(projection, stream);
    return cudaGetLastError();
  }

 private:
  std::array<Boundary, 3> boundary_;
  std::unique_ptr<residual::Chain> chain_;  // the residual layers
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
