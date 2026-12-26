// NeuFlow v2 in GMFlow's place in the GMFSS pair (nets/gmflow/pair_flow_net.h).
#include "gpu/nvidia/nets/neuflow/pair_flow.h"

#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <string>
#include <utility>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/gmflow/pair_flow_net.h"
#include "gpu/nvidia/nets/gmfss/pair_flow_glue.h"
#include "gpu/nvidia/nets/neuflow/net.h"
#include "onnx/neuflow_native.h"

namespace kirari::gpu::cuda {
namespace {

class NeuflowPairFlowNet final : public GmflowPairFlowNet {
 public:
  NeuflowPairFlowNet(std::unique_ptr<NeuflowNet> net, int height, int width)
      : net_(std::move(net)), height_(height), width_(width) {}

  // The images, whose place the flow takes.
  cudaError_t allocate() {
    return planes_.allocate(static_cast<std::size_t>(height_) * static_cast<std::size_t>(width_) * 4 *
                            sizeof(float));
  }

  State state(cudaStream_t stream, bool follows) const override {
    return {.reuse_left = ready_ && follows && stream_ == stream, .swapped = swapped_};
  }
  void commit(cudaStream_t stream, State s, bool ok) const override {
    stream_ = stream;
    swapped_ = s.swapped != s.reuse_left;
    ready_ = ok;
  }
  cudaError_t record(cudaStream_t stream, const void* frames, const GmflowPairOutput& out,
                     State s) const override {
    void* const planes = planes_.as<void>();
    if (const auto e = launch_gmfss_pair_flow_input(stream, frames, height_, width_, planes, out.half);
        e != cudaSuccess)
      return e;
    auto* const flow = static_cast<float*>(planes);
    // The second image of the call before is the first of this one.
    if (const auto e = net_->run(stream, planes, flow, s.reuse_left, s.swapped != s.reuse_left);
        e != cudaSuccess)
      return e;
    return launch_gmfss_pair_flow_output(stream, flow, height_, width_, {out.half[0], out.half[1]}, out.flow,
                                         out.metric);
  }

 private:
  std::unique_ptr<NeuflowNet> net_;
  int height_, width_;
  DeviceBuffer planes_;
  mutable cudaStream_t stream_ = nullptr;
  mutable bool ready_ = false, swapped_ = false;
};

}  // namespace

std::expected<std::unique_ptr<GmflowPairFlowNet>, Refusal> neuflow_pair_flow(const onnx::OnnxView& pair,
                                                                             int height, int width,
                                                                             cudaStream_t stream) {
  auto weights = onnx::neuflow_weights(pair);
  if (!weights) return std::unexpected(std::move(weights.error()));
  std::string error;
  auto net = NeuflowNet::create(*weights, height, width, stream, error);
  if (net == nullptr) {
    if (const auto lost = clear_error(); lost != cudaSuccess)
      return std::unexpected(lost_refusal(lost, "native NeuFlow"));
    return refuse(RefusalCode::FormatUnsupported, "native NeuFlow: " + error);
  }
  auto flow = std::make_unique<NeuflowPairFlowNet>(std::move(net), height, width);
  if (auto ok = cuda_check(flow->allocate(), "NeuFlow: images"); !ok)
    return std::unexpected(std::move(ok.error()));
  return flow;
}

}  // namespace kirari::gpu::cuda
