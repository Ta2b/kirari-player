// Native ArtCNN (nets/artcnn/net.h): the weights on the card, and the launch.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/nets/artcnn/net.h"
#include "gpu/nvidia/nets/artcnn/pack.h"
#include "gpu/nvidia/nets/artcnn/plan.h"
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
    const std::vector<std::uint32_t> w = artcnn::pack<S>(layers.conv, width);
    const artcnn::Plan plan = artcnn::plan<S>(height, width, card.sms);
    if (failure == cudaSuccess) failure = net->weights_.upload(w.data(), w.size() * sizeof(w[0]), nullptr);
    if (failure == cudaSuccess)
      failure = net->words_.upload(plan.words.data(), plan.words.size() * sizeof(plan.words[0]), nullptr);
    if (failure == cudaSuccess && plan.keep > 1)
      failure = net->kept_.allocate(static_cast<std::size_t>(plan.blocks) *
                                    static_cast<std::size_t>(plan.keep) * S::kKept);
    // The uploads are on the default stream; the network then runs on a non-blocking one.
    if (failure == cudaSuccess) failure = cudaStreamSynchronize(nullptr);
    if (failure != cudaSuccess) return nullptr;
    net->blocks_ = static_cast<unsigned>(plan.blocks);
    artcnn::Params& p = net->params_;
    p.weights = net->weights_.template as<const uint4>();
    p.height = height;
    p.width = width;
    p.words = net->words_.template as<const std::uint32_t>();
    p.most = plan.most;
    p.kept = net->kept_.template as<char>();
    p.keep = plan.keep;
    p.plane = 2L * height * width;
    for (int c = 0; c < 3; ++c) p.luma[c] = layers.luma[static_cast<std::size_t>(c)];
    p.red = -layers.luma[0] / layers.luma[1];
    p.blue = -layers.luma[2] / layers.luma[1];
    p.low = layers.low;
    p.high = layers.high;
    return net;
  }

  cudaError_t launch(cudaStream_t stream, const void* input, void* output) const override {
    artcnn::Params p = params_;
    p.in = static_cast<const char*>(input);
    p.second = p.in + p.plane;
    p.third = p.second + p.plane;
    p.out = static_cast<char*>(output);
    artcnn::stream<S><<<blocks_, artcnn::kThreads, S::kShared, stream>>>(p);
    return cudaGetLastError();
  }

 private:
  Net() = default;
  DeviceBuffer weights_, words_, kept_;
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
  if (std::max(height, width) > artcnn::kLargest) return refused("image too large");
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
    else if (channels == 16)
      net = make(artcnn::Shape<16>());
    else
      net = artcnn::keeps_columns(card.major) ? make(artcnn::Shape<32>())
                                              : make(artcnn::Shape<32, artcnn::kFull, false>());
  }
  if (!net) {
    static_cast<void>(cudaGetLastError());
    error = std::string("native ArtCNN: weight upload: ") + cudaGetErrorString(failure);
  }
  return net;
}

}  // namespace kirari::gpu::cuda
