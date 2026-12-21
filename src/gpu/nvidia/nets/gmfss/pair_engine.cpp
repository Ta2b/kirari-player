// The GMFSS pair engine under CUDA (engine.h, GmfssPairEngine): GMFlow's flow (nets/gmflow), the native
// FeatureNet and MetricNet, the reuse of the right image's features by the next pair, in one CUDA graph.
// Reference: GMFSS Fortuna Union, the pair exported by tools/gmfss/export_gmfss.py.
#include <algorithm>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "core/trace.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/gmflow/pair_flow_net.h"
#include "gpu/nvidia/nets/gmfss/engine.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/tensor_access.h"

namespace kirari::gpu::cuda {
namespace {

// The outputs of the pair exported by tools/gmfss/export_gmfss.py, in the order of GmfssPairEngine::Output.
constexpr std::array<std::string_view, GmfssPairEngine::kOutputs> kOutputNames{
    "half0",     "half1",     "feature0_1", "source0_2", "source0_3", "feature1_1", "source1_2",
    "source1_3", "motion0_1", "motion0_2",  "motion0_3", "motion1_1", "motion1_2",  "motion1_3"};

// The feature planes of an image at each level (feature_1, source_2, source_3).
constexpr std::array<std::int64_t, onnx::kGmfssFeatureLevels> kFeaturePlanes{64, 128, 192};
constexpr std::int64_t kMotionPlanes = 3;  // flow and metric
constexpr std::int64_t kImagePlanes = 3;

Shape planes_at(std::int64_t planes, int height, int width, int level) {
  return {.dims = {1, planes, height >> level, width >> level}};
}

// The shape of output o of the pair whose fusion is height × width.
Shape output_shape_of(std::size_t o, int height, int width) {
  if (o < GmfssPairEngine::kFeature0) return planes_at(kImagePlanes, height, width, 0);
  if (o < GmfssPairEngine::kMotion) {
    const auto level = static_cast<int>((o - GmfssPairEngine::kFeature0) % 3);
    return planes_at(kFeaturePlanes[static_cast<std::size_t>(level)], height, width, level);
  }
  return planes_at(kMotionPlanes, height, width, static_cast<int>((o - GmfssPairEngine::kMotion) % 3));
}

}  // namespace

GmfssPairEngine::~GmfssPairEngine() {
  if (metric_in_ != nullptr) static_cast<void>(cudaFree(metric_in_));
}

std::expected<std::unique_ptr<GmfssPairEngine>, Refusal> GmfssPairEngine::load_direct(
    std::span<const std::byte> pair, const onnx::GmfssPairNets& nets, int h, int w, cudaStream_t stream,
    bool feature_reuse, bool fast, int motion_height, int motion_width) {
  auto flow = GmflowPairFlowNet::create(pair, h, w, fast, motion_height, motion_width);
  // create already takes the ordinary GMFlow off Ada: a refusal of the fast one here is a native kernel that
  // fails on an Ada card (memory, shared memory). The ordinary GMFlow takes over, and the cause is kept for
  // the caller's log: a bug to fix, not to hide.
  std::string fast_refused;
  if (!flow && fast) {
    fast_refused = flow.error().detail;
    flow = GmflowPairFlowNet::create(pair, h, w, false, motion_height, motion_width);
  }
  if (!flow) return std::unexpected(std::move(flow.error()));
  std::string error;
  auto net = GmfssPairNativeNet::create(nets, h, w, stream, error);
  if (!net) return refuse(RefusalCode::FormatUnsupported, "CUDA GMFSS pair: " + error);
  auto engine = std::unique_ptr<GmfssPairEngine>(new GmfssPairEngine());
  engine->height_ = h;
  engine->width_ = w;
  engine->native_ = std::move(net);
  engine->gmflow_ = std::move(*flow);
  engine->feature_reuse_ = feature_reuse;
  engine->fast_refused_ = std::move(fast_refused);
  engine->contract_.inputs = {"frames"};
  engine->contract_.input_shapes = {
      Shape{.dims = {1, 2 * kImagePlanes, 2 * std::int64_t{h}, 2 * std::int64_t{w}}}};
  engine->contract_.outputs.assign(kOutputNames.begin(), kOutputNames.end());
  for (std::size_t o = 0; o < kOutputs; ++o)
    engine->contract_.output_shapes.push_back(output_shape_of(o, h, w));
  const auto bytes = static_cast<std::size_t>(onnx::kGmfssMetricPlanes) * static_cast<std::size_t>(h) *
                     static_cast<std::size_t>(w) * sizeof(std::uint16_t);
  if (auto ok = cuda_check(cudaMalloc(&engine->metric_in_, bytes), "CUDA GMFSS: MetricNet input"); !ok)
    return std::unexpected(std::move(ok.error()));
  engine->native_->trim();
  return engine;
}

std::span<const std::string> GmfssPairEngine::input_names() const {
  return contract_.inputs;
}

std::span<const std::string> GmfssPairEngine::output_names() const {
  return contract_.outputs;
}

std::span<const Tensor> GmfssPairEngine::take_right_features() {
  if (!std::exchange(reuse_next_, false) || right_features_.front().handle == 0) return {};
  return right_features_;
}

bool GmfssPairEngine::feature_already_bound(std::size_t output, const Tensor& tensor,
                                            std::span<const Tensor> reuse) const {
  for (std::size_t level = 0; level < reuse.size(); ++level) {
    if (output != kFeature0 + level) continue;
    const Tensor& from = reuse[level];
    return from.handle == tensor.handle && from.offset == tensor.offset && from.shape == tensor.shape &&
           from.type == tensor.type;
  }
  return false;
}

std::expected<void, Refusal> GmfssPairEngine::enqueue(cudaStream_t stream, std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs,
                                                      std::span<const Tensor> reuse) {
  if (inputs.size() != 1 || outputs.size() != kOutputs)
    return refuse(RefusalCode::ShapeInvalid, "native GMFSS: one input and fourteen outputs expected");
  auto result = enqueue_native(stream, inputs[0], outputs, reuse);
  if (feature_reuse_) {
    right_features_ = {};
    if (result) {
      for (std::size_t level = 0; level < right_features_.size(); ++level)
        right_features_[level] = outputs[kFeature1 + level];
    }
  }
  return result;
}

std::expected<void, Refusal> GmfssPairEngine::enqueue_native(cudaStream_t stream, const Tensor& frames,
                                                             std::span<const Tensor> outputs,
                                                             std::span<const Tensor> reuse) {
  // The kernels read and write the planes without any other guard: each tensor at the shape of the whole
  // pair.
  const auto matches = [](const Tensor& t, const Shape& shape) {
    return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
  };
  bool good = matches(frames, contract_.input_shapes[0]);
  for (std::size_t i = 0; i < outputs.size(); ++i)
    good = good && matches(outputs[i], contract_.output_shapes[i]);
  if (!good) return refuse(RefusalCode::ShapeInvalid, "native GMFSS: input or output shape");
  const bool follows = !reuse.empty();
  const auto chain = [&](const GmflowPairFlowNet::State& state) -> std::expected<void, Refusal> {
    if (auto ok = enqueue_flow(stream, frames, outputs, state); !ok) return ok;
    {
      KIRARI_TRACE("gmfss.pair.featurenet");
      if (auto ok = enqueue_piece(stream, GmfssPairNativeNet::kFeatureNet, frames, outputs, reuse); !ok)
        return ok;
    }
    KIRARI_TRACE("gmfss.pair.metricnet");
    return enqueue_piece(stream, GmfssPairNativeNet::kMetricNet, frames, outputs);
  };
  // GMFlow's state (A resumed, and where) enters the key; it moves forward as if the job had been queued.
  const GmflowPairFlowNet::State state = gmflow_->state(stream, follows);
  const FusedGraphs::Key key{fused_key(std::span(&frames, 1)), fused_key(outputs), fused_key(reuse),
                             static_cast<std::uintptr_t>(state.reuse_left) |
                                 static_cast<std::uintptr_t>(state.swapped) << 1U |
                                 static_cast<std::uintptr_t>(follows) << 2U};
  auto queued = graphs_.launch(stream, key, [&] { return chain(state); });
  gmflow_->commit(stream, state, queued.has_value());
  return queued;
}

std::expected<void, Refusal> GmfssPairEngine::enqueue_flow(cudaStream_t stream, const Tensor& frames,
                                                           std::span<const Tensor> outputs,
                                                           const GmflowPairFlowNet::State& state) const {
  KIRARI_TRACE("gmfss.pair.gmflow");
  GmflowPairOutput views{.half = {tensor_address(outputs[kHalf0]), tensor_address(outputs[kHalf1])},
                         .flow = {},
                         .metric = metric_in_};
  for (std::size_t i = 0; i < views.flow.size(); ++i) views.flow[i] = tensor_address(outputs[kMotion + i]);
  return cuda_check(gmflow_->record(stream, tensor_address(frames), views, state), "native GMFlow");
}

std::expected<void, Refusal> GmfssPairEngine::enqueue_piece(cudaStream_t stream, int piece,
                                                            const Tensor& frames,
                                                            std::span<const Tensor> outputs,
                                                            std::span<const Tensor> reuse) const {
  const auto out = [&](std::size_t o) -> const Tensor& { return outputs[o]; };
  if (piece == GmfssPairNativeNet::kMetricNet) {
    // The MetricNet, which writes the third plane of the motions.
    GmfssPairMotion motion;
    for (std::size_t i = 0; i < motion.motion.size(); ++i)
      motion.motion[i] = tensor_address(out(kMotion + i));
    return cuda_check(native_->metric(stream, metric_in_, motion), "native GMFSS: MetricNet");
  }
  // The FeatureNet of each image (the first three planes of frames, then the next three).
  const auto* images = static_cast<const std::uint8_t*>(tensor_address(frames));
  const auto image_bytes = static_cast<std::size_t>(kImagePlanes) * 4U * static_cast<std::size_t>(height_) *
                           static_cast<std::size_t>(width_) * 2U;
  if (!reuse.empty()) {
    KIRARI_TRACE("gmfss.pair.featurenet.reuse");
    for (std::size_t level = 0; level < reuse.size(); ++level) {
      if (feature_already_bound(kFeature0 + level, out(kFeature0 + level), reuse)) continue;
      const auto channels = static_cast<std::size_t>(kFeaturePlanes[level]);
      const auto size = channels * static_cast<std::size_t>(height_ >> level) *
                        static_cast<std::size_t>(width_ >> level) * sizeof(std::uint16_t);
      if (auto ok =
              cuda_check(cudaMemcpyAsync(tensor_address(out(kFeature0 + level)), tensor_address(reuse[level]),
                                         size, cudaMemcpyDeviceToDevice, stream),
                         "native GMFSS: features of the previous pair");
          !ok)
        return ok;
    }
  }
  for (std::size_t side = reuse.empty() ? 0 : 1; side < 2; ++side) {
    GmfssPairFeatures levels;
    for (std::size_t j = 0; j < levels.levels.size(); ++j)
      levels.levels[j] = tensor_address(out(kFeature0 + 3 * side + j));
    if (auto ok = cuda_check(native_->features(stream, images + side * image_bytes, levels),
                             "native GMFSS: FeatureNet");
        !ok)
      return ok;
  }
  return {};
}

}  // namespace kirari::gpu::cuda
