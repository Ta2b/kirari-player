// GMFSS's native GridNet (nets/gmfss/net.h): the convolutions planned once by the version of
// nets/gmfss/network.cuh the card runs, which asks for its inputs when they read them (nets/gmfss/splat.h).
// Here, the output, unless the network writes the image itself: from 8 channels per pixel into three clamped
// planes.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/gmfss/net.h"
#include "gpu/nvidia/nets/gmfss/network.cuh"

namespace kirari::gpu::cuda {
namespace {

using gmfss_plan::blocks_for;
using onnx::GmfssGrid;

// The output: the first three of the 8 channels per pixel, clamped to [0, 1], in three planes.
__global__ void unpack_image(const __half* in, long plane, __half* out) {
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= plane) return;
#pragma unroll
  for (int c = 0; c < 3; ++c)
    out[c * plane + i] = __float2half(fminf(fmaxf(__half2float(in[i * 8 + c]), 0.F), 1.F));
}

class Net final : public GmfssNativeNet {
 public:
  Net(int height, int width)
      : height_(height), width_(width), net_(gmfss_plan::make_network(height, width)) {}

  bool plan(const GmfssGrid& grid, cudaStream_t stream, std::string& error) {
    if (!check(grid, error)) return false;
    std::array<int, splat::kLevels> channels{};
    for (std::size_t level = 0; level < channels.size(); ++level)
      channels[level] = grid.tensors[level + 1].channels / 2;
    inputs_ = splat::GridInputs::create(height_, width_, channels, error);
    if (inputs_ == nullptr) return false;
    out_ = static_cast<int>(grid.tensors.size()) - 1;
    const gmfss_plan::Io io{.external = {},
                            .image = -1,
                            .grouped = {},
                            .written = {},
                            .kept = {out_},
                            .rgb = out_,
                            .inputs = inputs_.get()};
    if (!net_->plan(grid, io, stream, error)) return false;
    const auto bytes = static_cast<std::size_t>(std::max<std::int64_t>(net_->zone_bytes(), 256));
    if (const cudaError_t result = zone_.allocate(bytes); result != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      error = std::string("native GMFSS area: ") + cudaGetErrorString(result);
      return false;
    }
    return true;
  }

  bool tail() const override { return net_->tail(); }
  const splat::GridInputs& inputs() const override { return *inputs_; }

  cudaError_t run(cudaStream_t stream, const std::array<splat::Side, 2>& sides, void* out) const override {
    std::array<const void*, gmfss_plan::kPushed> pushed{};
    for (int side = 0; side < 2; ++side) {
      const splat::Side& from = sides[static_cast<std::size_t>(side)];
      pushed[static_cast<std::size_t>(gmfss_plan::image_of(side))] = from.image;
      for (int level = 0; level < splat::kLevels; ++level)
        pushed[static_cast<std::size_t>(gmfss_plan::features_of(side, level))] =
            from.features[static_cast<std::size_t>(level)];
    }
    auto* rgb = static_cast<__half*>(out);
    void* zone = zone_.as<void>();
    if (!net_->run(stream, zone, pushed, rgb)) {
      const long full = 4L * height_ * width_;
      unpack_image<<<blocks_for(full), 256, 0, stream>>>(gmfss_plan::Network::at(zone, net_->tensor(out_)),
                                                         full, rgb);
    }
    return cudaGetLastError();
  }

 private:
  // The inputs as the splats fill them: the images in sixteen channels, then the features of both sides, a
  // level each.
  static bool check(const GmfssGrid& grid, std::string& error) {
    if (grid.tensors.size() <= static_cast<std::size_t>(onnx::kGmfssGridInputs) || grid.steps.empty()) {
      error = "empty network";
      return false;
    }
    for (int i = 0; i < onnx::kGmfssGridInputs; ++i) {
      const onnx::GmfssGridTensor& t = grid.tensors[static_cast<std::size_t>(i)];
      if (t.level == std::max(i - 1, 0) && (i > 0 || t.channels == 16)) continue;
      error = "input x" + std::to_string(i) + " of an unexpected shape";
      return false;
    }
    return true;
  }

  int height_;
  int width_;
  std::unique_ptr<gmfss_plan::Network> net_;
  std::unique_ptr<splat::GridInputs> inputs_;
  int out_ = 0;
  DeviceBuffer zone_;
};

}  // namespace

std::unique_ptr<GmfssNativeNet> GmfssNativeNet::create(const onnx::GmfssGrid& grid, int height, int width,
                                                       cudaStream_t stream, std::string& error) {
  if (height < 32 || width < 32 || height % 32 != 0 || width % 32 != 0) {
    error = "fusion size: multiples of 32 expected";
    return nullptr;
  }
  auto net = std::make_unique<Net>(height, width);
  if (!net->plan(grid, stream, error)) return nullptr;
  // The uploads on stream finished before another lane (playback) launches the network.
  if (const cudaError_t result = cudaStreamSynchronize(stream); result != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = std::string("loading: ") + cudaGetErrorString(result);
    return nullptr;
  }
  return net;
}

}  // namespace kirari::gpu::cuda
