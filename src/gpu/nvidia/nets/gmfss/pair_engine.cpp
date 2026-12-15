#include <algorithm>
#include <cstdint>
#include <format>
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

// Les sorties de la paire exportée par tools/gmfss/export_gmfss.py, dans l'ordre de GmfssPairEngine::Output.
constexpr std::array<std::string_view, GmfssPairEngine::kOutputs> kOutputNames{
    "half0",     "half1",     "feature0_1", "source0_2", "source0_3", "feature1_1", "source1_2",
    "source1_3", "motion0_1", "motion0_2",  "motion0_3", "motion1_1", "motion1_2",  "motion1_3"};

// Les plans des caractéristiques d'une image à chaque niveau (feature_1, source_2, source_3).
constexpr std::array<std::int64_t, onnx::kGmfssFeatureLevels> kFeaturePlanes{64, 128, 192};
constexpr std::int64_t kMotionPlanes = 3;  // flot et métrique
constexpr std::int64_t kImagePlanes = 3;

Shape planes_at(std::int64_t planes, int height, int width, int level) {
  return {.dims = {1, planes, height >> level, width >> level}};
}

// La forme de la sortie o de la paire dont la fusion est de height × width.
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
  // GMFlow rapide n'existe que sur Ada : ailleurs, le GMFlow natif ordinaire.
  if (!flow && fast) flow = GmflowPairFlowNet::create(pair, h, w, false, motion_height, motion_width);
  if (!flow) return std::unexpected(std::move(flow.error()));
  std::string error;
  auto net = GmfssPairNativeNet::create(nets, h, w, stream, error);
  if (!net) return refuse(RefusalCode::FormatUnsupported, "Paire GMFSS CUDA : " + error);
  auto engine = std::unique_ptr<GmfssPairEngine>(new GmfssPairEngine());
  engine->height_ = h;
  engine->width_ = w;
  engine->native_ = std::move(net);
  engine->gmflow_ = std::move(*flow);
  engine->feature_reuse_ = feature_reuse;
  engine->contract_.inputs = {"frames"};
  engine->contract_.input_shapes = {
      Shape{.dims = {1, 2 * kImagePlanes, 2 * std::int64_t{h}, 2 * std::int64_t{w}}}};
  engine->contract_.outputs.assign(kOutputNames.begin(), kOutputNames.end());
  for (std::size_t o = 0; o < kOutputs; ++o)
    engine->contract_.output_shapes.push_back(output_shape_of(o, h, w));
  const auto bytes = static_cast<std::size_t>(onnx::kGmfssMetricPlanes) * static_cast<std::size_t>(h) *
                     static_cast<std::size_t>(w) * sizeof(std::uint16_t);
  if (auto ok = cuda_check(cudaMalloc(&engine->metric_in_, bytes), "GMFSS CUDA : entrée du MetricNet"); !ok)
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
    return refuse(RefusalCode::ShapeInvalid, "GMFSS natif : une entrée et quatorze sorties attendues");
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
  // Les noyaux lisent et écrivent les plans sans autre garde : chaque tenseur à la forme de la paire entière.
  const auto matches = [](const Tensor& t, const Shape& shape) {
    return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
  };
  bool good = matches(frames, contract_.input_shapes[0]);
  for (std::size_t i = 0; i < outputs.size(); ++i)
    good = good && matches(outputs[i], contract_.output_shapes[i]);
  if (!good) return refuse(RefusalCode::ShapeInvalid, "GMFSS natif : forme d'entrée ou de sortie");
  const bool follows = !reuse.empty();
  const auto chain = [&](const GmflowPairFlowNet::State& state) -> std::expected<void, Refusal> {
    if (auto ok = enqueue_flow(stream, frames, outputs, state); !ok) return ok;
    {
      KIRARI_TRACE("gmfss.paire.featurenet");
      if (auto ok = enqueue_piece(stream, GmfssPairNativeNet::kFeatureNet, frames, outputs, reuse); !ok)
        return ok;
    }
    KIRARI_TRACE("gmfss.paire.metricnet");
    return enqueue_piece(stream, GmfssPairNativeNet::kMetricNet, frames, outputs);
  };
  // L'état de GMFlow (A reprise, et où) entre dans la clé ; il avance comme si le travail avait été enfilé.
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
  KIRARI_TRACE("gmfss.paire.gmflow");
  GmflowPairOutput views{.half = {tensor_address(outputs[kHalf0]), tensor_address(outputs[kHalf1])},
                         .flow = {},
                         .metric = metric_in_};
  for (std::size_t i = 0; i < views.flow.size(); ++i) views.flow[i] = tensor_address(outputs[kMotion + i]);
  return cuda_check(gmflow_->record(stream, tensor_address(frames), views, state), "GMFlow natif");
}

std::expected<void, Refusal> GmfssPairEngine::enqueue_piece(cudaStream_t stream, int piece,
                                                            const Tensor& frames,
                                                            std::span<const Tensor> outputs,
                                                            std::span<const Tensor> reuse) const {
  const auto out = [&](std::size_t o) -> const Tensor& { return outputs[o]; };
  if (piece == GmfssPairNativeNet::kMetricNet) {
    // Le MetricNet, qui écrit le troisième plan des mouvements.
    GmfssPairMotion motion;
    for (std::size_t i = 0; i < motion.motion.size(); ++i)
      motion.motion[i] = tensor_address(out(kMotion + i));
    return cuda_check(native_->metric(stream, metric_in_, motion), "GMFSS natif : MetricNet");
  }
  // Le FeatureNet de chaque image (les trois premiers plans de frames, puis les trois suivants).
  const auto* images = static_cast<const std::uint8_t*>(tensor_address(frames));
  const auto image_bytes = static_cast<std::size_t>(kImagePlanes) * 4U * static_cast<std::size_t>(height_) *
                           static_cast<std::size_t>(width_) * 2U;
  if (!reuse.empty()) {
    KIRARI_TRACE("gmfss.paire.featurenet.reprise");
    for (std::size_t level = 0; level < reuse.size(); ++level) {
      if (feature_already_bound(kFeature0 + level, out(kFeature0 + level), reuse)) continue;
      const auto channels = static_cast<std::size_t>(kFeaturePlanes[level]);
      const auto size = channels * static_cast<std::size_t>(height_ >> level) *
                        static_cast<std::size_t>(width_ >> level) * sizeof(std::uint16_t);
      if (auto ok =
              cuda_check(cudaMemcpyAsync(tensor_address(out(kFeature0 + level)), tensor_address(reuse[level]),
                                         size, cudaMemcpyDeviceToDevice, stream),
                         "GMFSS natif : caractéristiques de la paire précédente");
          !ok)
        return ok;
    }
  }
  for (std::size_t side = reuse.empty() ? 0 : 1; side < 2; ++side) {
    GmfssPairFeatures levels;
    for (std::size_t j = 0; j < levels.levels.size(); ++j)
      levels.levels[j] = tensor_address(out(kFeature0 + 3 * side + j));
    if (auto ok = cuda_check(native_->features(stream, images + side * image_bytes, levels),
                             "GMFSS natif : FeatureNet");
        !ok)
      return ok;
  }
  return {};
}

}  // namespace kirari::gpu::cuda
