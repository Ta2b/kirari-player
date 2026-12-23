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
constexpr std::size_t kStateHalves = static_cast<std::size_t>(kWidth) * kHeight * kChannels;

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
  return conv.cin == kChannels && conv.cout == kChannels && conv.stride == 1 && !conv.transposed &&
         conv.scale.size() == kChannels &&
         conv.weights.size() == static_cast<std::size_t>(9 * kChannels * kChannels) &&
         conv.bias.size() == kChannels && conv.slope.size() == kChannels;
}

// In f32 sums, the shared direct kernel, β folded into the weights as in every native ResConv
// (kernels/conv/weights.cu), the model's own slopes.
cudaError_t prepare_residual(rn::Layer& layer, const RifeNativeConv& conv, cudaStream_t stream) {
  layer.kind = rn::Kind::kSame;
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
  cudaError_t setup(std::span<const RifeNativeConv> layers, bool fast, cudaStream_t stream) {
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
    if (auto status = prepare_residuals(layers.subspan(2, residuals_.size()), fast, stream);
        status != cudaSuccess)
      return status;
    // The output of the first Conv, its cache, then the states of the residual layers without a chain.
    const std::size_t states = chain_ ? 0 : 2 * kStateHalves * sizeof(__half);
    if (auto status = workspace_.allocate(kMiddleBytes + cache_bytes() + states); status != cudaSuccess)
      return status;
    // The narrow grid does not compute the fragments outside the image: the cache starts at zero there.
    if (auto status = cudaMemsetAsync(workspace_.as<std::byte>() + kMiddleBytes, 0, cache_bytes(), stream);
        status != cudaSuccess)
      return status;
    return cudaStreamSynchronize(stream);
  }

  cudaError_t prepare_residuals(std::span<const RifeNativeConv> layers, bool fast, cudaStream_t stream) {
    if (!std::ranges::all_of(layers, matches_residual)) return cudaErrorInvalidValue;
    const auto taken = [&](const RifeNativeConv& layer) { return residual::takes(layer, fast); };
    cudaError_t error = cudaSuccess;
    if (std::ranges::all_of(layers, taken))
      chain_ = residual::Chain::create(layers, kHeight, kWidth, stream, error);
    else
      for (std::size_t i = 0; i < residuals_.size() && error == cudaSuccess; ++i)
        error = prepare_residual(residuals_[i], layers[i], stream);
    return error;
  }

  std::size_t cache_bytes() const {
    const dim3 grid = boundary_[0].layer.grid;
    return static_cast<std::size_t>(grid.x) * grid.y * grid.z * rn::kThreads * 12U * sizeof(float4);
  }

  cudaError_t enqueue(cudaStream_t stream, void* output, bool reuse,
                      const DrbaGlueParams& glue) const override {
    auto* const base = workspace_.as<std::byte>();
    auto* const mid = reinterpret_cast<__half*>(base);
    auto* const state =
        chain_ ? chain_->input() : reinterpret_cast<__half*>(base + kMiddleBytes + cache_bytes());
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
    auto reduction = second.params(mid, state);
    reduction.out_gap = chain_ ? chain_->gap() : 0;
    rn::conv_kernel<16, 48, 3, 2, 1, rn::In::kNhwc, rn::Out::kNhwc, rn::Acc::kF32>
        <<<second.layer.grid, rn::kThreads, second.layer.smem, stream>>>(reduction);
    if (auto result = chain_ ? chain_->run(stream) : residuals(stream, state); result != cudaSuccess)
      return result;
    auto projection = boundary_[2].params(chain_ ? chain_->output() : state, static_cast<__half*>(output));
    projection.in_gap = chain_ ? chain_->gap() : 0;
    drba_tail_projection::launch(projection, stream);
    return cudaGetLastError();
  }

 private:
  // In f32 sums, between state and the part of the workspace that follows it; there are eight of them: the
  // last one leaves its output in state.
  cudaError_t residuals(cudaStream_t stream, __half* state) const {
    auto* next = state + kStateHalves;
    for (const auto& layer : residuals_) {
      layer.launch(layer.grid, layer.smem, stream,
                   rn::params(layer, state, next, nullptr, layer.w.as<const void>()));
      std::swap(state, next);
    }
    return cudaGetLastError();
  }

  std::array<Boundary, 3> boundary_;
  std::array<rn::Layer, 8> residuals_;
  std::unique_ptr<residual::Chain> chain_;  // the residual layers in f16 sums, null in f32
  DeviceBuffer workspace_;
};

}  // namespace

std::unique_ptr<DrbaTailNative> DrbaTailNative::create(std::span<const RifeNativeConv> layers, bool fast,
                                                       cudaStream_t stream, cudaError_t& error) {
  auto native = std::make_unique<Native>();
  error = native->setup(layers, fast, stream);
  if (error != cudaSuccess) return {};
  return native;
}

}  // namespace kirari::gpu::cuda
