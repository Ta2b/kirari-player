// The encoder (encoder.h), a launch per layer of the common kernel (kernels/conv/conv.cuh), in f16 sums. Two
// tensors of sixteen channels take turns between the layers.
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/nets/tfix/encoder.h"
#include "gpu/nvidia/nets/tfix/frame.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda::tfix {
namespace {

using namespace conv_native;

constexpr int kChannels = 16, kLayers = 4;

struct Layer {
  DeviceBuffer weights, bias, slope;
};

template <int Stride, int Rows, In From>
void launch(const Params& p, cudaStream_t stream) {
  constexpr int kTile = kWarps * Rows;
  const dim3 grid(static_cast<unsigned>((p.ow + kTW - 1) / kTW),
                  static_cast<unsigned>((p.oh + kTile - 1) / kTile));
  conv_kernel<kChannels, kChannels, 3, Stride, Rows, From, Out::kNhwc, Acc::kF16>
      <<<grid, kThreads, smem_bytes(kChannels, kChannels, 3, Stride, Rows), stream>>>(p);
}

class Loaded final : public Encoder {
 public:
  Loaded(int height, int width) : height_(height), width_(width) {}

  static bool takes(const RifeNativePiece& layers) {
    if (layers.size() != kLayers) return false;
    for (std::size_t i = 0; i < kLayers; ++i) {
      const RifeNativeConv& l = layers[i];
      const bool first = i == 0, last = i + 1 == kLayers;
      if (l.cin != (first ? kernels::kTfixImage : kChannels) ||
          l.cout != (last ? kernels::kTfixTraits : kChannels) || l.stride != (first ? 2 : 1) ||
          l.transposed || l.slope.empty() != last || !l.scale.empty() || !l.depth.empty())
        return false;
    }
    return true;
  }

  cudaError_t load(const RifeNativePiece& layers, cudaStream_t stream) {
    for (std::size_t i = 0; i < kLayers; ++i) {
      const RifeNativeConv& conv = layers[i];
      Layer& to = layers_[i];
      const Dense dense = dense_weights(conv, i == 0 ? Kind::kImage : Kind::kSame, kChannels);
      const std::vector<std::uint32_t> weights = packed_weights(dense, kChannels);
      cudaError_t error = to.weights.upload(weights.data(), weights.size() * sizeof(std::uint32_t), stream);
      if (error == cudaSuccess)
        error = to.bias.upload(dense.bias.data(), dense.bias.size() * sizeof(float), stream);
      if (error == cudaSuccess && !conv.slope.empty())
        error = to.slope.upload(conv.slope.data(), conv.slope.size() * sizeof(float), stream);
      if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
  }

  std::int64_t workspace_bytes() const override { return 2 * tensor_bytes(); }

  cudaError_t run(cudaStream_t stream, const void* image, void* workspace,
                  const void*& encoded) const override {
    auto* const area = static_cast<std::byte*>(workspace);
    __half* const turn[2] = {reinterpret_cast<__half*>(area),
                             reinterpret_cast<__half*>(area + tensor_bytes())};
    Params first = params(0, static_cast<const __half*>(image), turn[0]);
    first.ih = height_;
    first.iw = width_;
    first.in_plane = static_cast<long>(height_) * width_;
    launch<2, 1, In::kImage>(first, stream);
    launch<1, 2, In::kNhwc>(params(1, turn[0], turn[1]), stream);
    launch<1, 2, In::kNhwc>(params(2, turn[1], turn[0]), stream);
    Params last = params(3, turn[0], turn[1]);
    last.out_ld = last.out_ch = kEncoded;
    launch<1, 2, In::kNhwc>(last, stream);
    encoded = turn[1];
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

  int height_, width_;
  std::array<Layer, kLayers> layers_;
};

}  // namespace

std::unique_ptr<Encoder> Encoder::create(const RifeNativePiece& layers, int height, int width,
                                         cudaStream_t stream, cudaError_t& error) {
  if (height <= 0 || width <= 0 || height % 2 != 0 || width % 2 != 0 || !Loaded::takes(layers)) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto encoder = std::make_unique<Loaded>(height, width);
  error = encoder->load(layers, stream);
  return error == cudaSuccess ? std::move(encoder) : nullptr;
}

}  // namespace kirari::gpu::cuda::tfix
