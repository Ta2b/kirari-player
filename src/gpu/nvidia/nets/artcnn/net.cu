// Native ArtCNN (nets/artcnn/net.h): the weights on the card, and the launch.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/nets/artcnn/net.h"
#include "gpu/nvidia/nets/artcnn/pack.h"
#include "gpu/nvidia/nets/artcnn/stream.cuh"

namespace kirari::gpu::cuda {
namespace {

template <class S>
class Net final : public ArtcnnNet {
 public:
  static std::unique_ptr<ArtcnnNet> create(const ArtcnnLayers& layers, int height, int width,
                                           const Card& card, cudaError_t& failure) {
    auto net = std::unique_ptr<Net>(new Net());
    failure = allow_shared(artcnn::stream<S>, S::kShared);
    const std::vector<std::uint32_t> w = artcnn::pack<artcnn::Shape<S::kChannels>>(layers.conv, width);
    if (failure == cudaSuccess) failure = net->weights_.upload(w.data(), w.size() * sizeof(w[0]), nullptr);
    // The upload is on the default stream; the network then runs on a non-blocking one.
    if (failure == cudaSuccess) failure = cudaStreamSynchronize(nullptr);
    if (failure != cudaSuccess) return nullptr;
    artcnn::Params& p = net->params_;
    p.weights = net->weights_.template as<const uint4>();
    p.height = height;
    p.width = width;
    p.strips = std::max(1, (width - S::kReach + S::kUseful) / S::kUseful);
    p.down = (height + artcnn::kRows - 1) / artcnn::kRows;
    p.plane = 2L * height * width;
    for (int c = 0; c < 3; ++c) p.luma[c] = layers.luma[static_cast<std::size_t>(c)];
    p.red = -layers.luma[0] / layers.luma[1];
    p.blue = -layers.luma[2] / layers.luma[1];
    p.low = layers.low;
    p.high = layers.high;
    // A block per SM, as long as its table has room for its stages: its share, and those before each piece.
    const int all = p.strips * p.down;
    int blocks = std::min(card.sms, all);
    const auto most = [&] {
      unsigned stages = 0;
      for (int i = 0; i < blocks; ++i)
        stages = std::max(stages,
                          artcnn::share<S>(static_cast<unsigned>(i) + 1U, static_cast<unsigned>(blocks), p) -
                              artcnn::share<S>(static_cast<unsigned>(i), static_cast<unsigned>(blocks), p));
      return static_cast<int>(stages) + S::kWarm + (static_cast<int>(stages) / p.down + 2) * S::kTop;
    };
    while (most() > S::kStages) blocks += card.sms;
    net->blocks_ = static_cast<unsigned>(blocks);
    return net;
  }

  cudaError_t launch(cudaStream_t stream, const void* input, void* output) const override {
    artcnn::Params p = params_;
    p.in = static_cast<const char*>(input);
    p.out = static_cast<char*>(output);
    artcnn::stream<S><<<blocks_, artcnn::kThreads, S::kShared, stream>>>(p);
    return cudaGetLastError();
  }

 private:
  Net() = default;
  DeviceBuffer weights_;
  artcnn::Params params_;
  unsigned blocks_ = 1;
};

}  // namespace

std::unique_ptr<ArtcnnNet> ArtcnnNet::create(const ArtcnnLayers& layers, int height, int width,
                                             std::string& error, cudaError_t& failure) {
  failure = cudaSuccess;
  const auto refused = [&](const std::string& why) {
    error = "native ArtCNN: " + why;
    return nullptr;
  };
  if (height <= 0 || width <= 0) return refused("empty size");
  const int channels = layers.conv[0].cout;
  for (int i = 0; i < ArtcnnLayers::kCount; ++i) {
    const RifeNativeConv& conv = layers.conv[static_cast<std::size_t>(i)];
    if (conv.cin != (i == 0 ? 1 : channels) || conv.cout != (i + 1 == ArtcnnLayers::kCount ? 4 : channels))
      return refused("channels differ from one layer to the next");
  }
  if (std::fabs(layers.luma[0] + layers.luma[1] + layers.luma[2] - 1.F) > 1e-3F || layers.luma[1] <= 0.F)
    return refused("the luma is not a mean of the colours");
  if (channels != 16 && channels != 32)
    return refused(std::to_string(channels) + " channels, 16 or 32 expected");
  Card card;
  std::unique_ptr<ArtcnnNet> net;
  if (failure = read_card(card); failure == cudaSuccess) {
    const auto make = [&]<class S>(S) { return Net<S>::create(layers, height, width, card, failure); };
    if (card.turing)
      net = channels == 32 ? make(artcnn::Shape<32, artcnn::kTuring>())
                           : make(artcnn::Shape<16, artcnn::kTuring>());
    else
      net = channels == 32 ? make(artcnn::Shape<32>()) : make(artcnn::Shape<16>());
  }
  if (!net) {
    static_cast<void>(cudaGetLastError());
    error = std::string("native ArtCNN: weight upload: ") + cudaGetErrorString(failure);
  }
  return net;
}

}  // namespace kirari::gpu::cuda
