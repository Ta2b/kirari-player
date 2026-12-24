// GMFlow's global matching and the propagation of its flow under CUDA (net.h): the weights checked, then the
// version of the card, that of resident_global.cu or, on an RTX 20, the launches of global_kernels.cu and the
// projections of the transformer's GEMM (attention_net.cu). Reference: GMFlow (arXiv 2111.13680).
#include <cstdint>
#include <limits>
#include <utility>

#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/nets/gmflow/kernels.h"
#include "gpu/nvidia/nets/gmflow/net.h"

namespace kirari::gpu::cuda {
namespace {

constexpr std::size_t kModel = onnx::kGmflowModel;

class LayerGlobal final : public GmflowGlobalNet {
 public:
  LayerGlobal(std::unique_ptr<GmflowPropagationNet> projections, int height, int width)
      : projections_(std::move(projections)), height_(height), width_(width) {}

  std::size_t scratch_bytes() const override { return 2 * tensor_bytes(); }

  cudaError_t match(cudaStream_t stream, const void* tokens, void* /*scratch*/, void* out) const override {
    return launch_gmflow_global_match(stream, tokens, height_, width_, out);
  }
  cudaError_t propagate(cudaStream_t stream, const void* tokens, const void* flow, void* scratch,
                        void* out) const override {
    void* const keys = static_cast<std::byte*>(scratch) + tensor_bytes();
    if (const auto e =
            projections_->project(stream, tokens, static_cast<long>(height_) * width_, true, scratch, keys);
        e != cudaSuccess)
      return e;
    return launch_gmflow_global_propagate(stream, scratch, keys, flow, height_, width_, out);
  }

 private:
  std::size_t tensor_bytes() const {
    return 2 * static_cast<std::size_t>(height_) * static_cast<std::size_t>(width_) * kModel *
           sizeof(std::uint16_t);
  }

  std::unique_ptr<GmflowPropagationNet> projections_;
  int height_, width_;
};

}  // namespace

std::unique_ptr<GmflowGlobalNet> make_layer_global(const onnx::GmflowPropagation& weights, int height,
                                                   int width, std::string& error) {
  auto projections = GmflowPropagationNet::create(weights, error);
  if (!projections) return nullptr;
  return std::make_unique<LayerGlobal>(std::move(projections), height, width);
}

std::unique_ptr<GmflowGlobalNet> GmflowGlobalNet::create(const onnx::GmflowPropagation& weights, int height,
                                                         int width, std::string& error) {
  const auto area = static_cast<std::int64_t>(height) * width;
  if (height < 1 || width < 1 || area > std::numeric_limits<int>::max() / 4) {
    error = "GMFlow global matching: invalid token grid";
    return nullptr;
  }
  for (const onnx::GmflowProjection* p : {&weights.query, &weights.keys})
    if (p->weights.size() != kModel * kModel || p->bias.size() != kModel) {
      error = "GMFlow global matching: propagation weights or bias";
      return nullptr;
    }
  if (!resident::supported()) return make_layer_global(weights, height, width, error);
  bands::Card card;
  if (!resident::read_card(card, error)) return nullptr;
  return make_resident_global(weights, height, width, card, error);
}

}  // namespace kirari::gpu::cuda
