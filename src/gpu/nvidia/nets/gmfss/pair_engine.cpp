#include <algorithm>
#include <cstdint>
#include <format>
#include <numeric>
#include <string_view>
#include <utility>

#include "core/trace.h"
#include "core/utf8_path.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/gmflow/pair_flow_net.h"
#include "gpu/nvidia/nets/gmfss/engine.h"
#include "gpu/nvidia/sched/graphs.h"

namespace kirari::gpu::cuda {
namespace {

// Les sorties de la paire exportée par tools/gmfss/export_gmfss.py, dans l'ordre de GmfssPairEngine::Output.
constexpr std::array<std::string_view, GmfssPairEngine::kOutputs> kOutputNames{
    "half0",     "half1",     "feature0_1", "source0_2", "source0_3", "feature1_1", "source1_2",
    "source1_3", "motion0_1", "motion0_2",  "motion0_3", "motion1_1", "motion1_2",  "motion1_3"};

// Les plans des caractéristiques d'une image à chaque niveau (feature_1, source_2, source_3).
constexpr std::array<std::int64_t, prepare::kGmfssFeatureLevels> kFeaturePlanes{64, 128, 192};
constexpr std::int64_t kFlowPlanes = 2;    // le flot, les deux premiers plans d'un mouvement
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

std::expected<std::size_t, Refusal> find_name(std::span<const std::string> names, std::string_view name,
                                              std::string_view engine) {
  const auto found = std::ranges::find(names, name);
  if (found == names.end())
    return refuse(RefusalCode::GraphInvalid,
                  std::format("GMFSS natif : sortie « {} » absente du moteur {}", name, engine));
  return static_cast<std::size_t>(found - names.begin());
}

bool planar(const TrtEngine& engine) {
  for (std::size_t i = 0; i < engine.input_names().size(); ++i) {
    if (engine.input_pitch(i) != 0) return false;
  }
  for (std::size_t i = 0; i < engine.output_names().size(); ++i) {
    if (engine.output_pitch(i) != 0) return false;
  }
  return true;
}

}  // namespace

GmfssPairEngine::~GmfssPairEngine() {
  if (metric_in_ != nullptr) static_cast<void>(cudaFree(metric_in_));
}

std::expected<void, Refusal> GmfssPairEngine::check_piece(const TrtEngine& engine, int h, int w,
                                                          const prepare::GmfssPairCut* cut,
                                                          std::span<std::size_t> map) {
  const auto bad = [](std::string_view what) {
    return refuse(RefusalCode::ShapeInvalid, std::format("GMFSS natif : {} de forme inattendue", what));
  };
  const std::size_t count = cut ? kFlowOutputs : kOutputs;
  const Shape frames{.dims = {1, 2 * kImagePlanes, 2 * std::int64_t{h}, 2 * std::int64_t{w}}};
  if (engine.input_names().size() != 1 || engine.output_names().size() != count || !engine.static_inputs() ||
      !planar(engine) || engine.input_names()[0] != "frames" || engine.input_shape(0) != frames ||
      (!map.empty() && map.size() != count))
    return bad("paire ou flot");
  std::array<bool, kOutputs> seen{};
  for (std::size_t j = 0; j < count; ++j) {
    const bool flow_j = cut && j >= 1 && j <= prepare::kGmfssPairFlows;
    const std::string_view name = !cut     ? kOutputNames[j]
                                  : j == 0 ? std::string_view(cut->metric_input)
                                  : flow_j ? std::string_view(cut->flows[j - 1])
                                           : kOutputNames[j - 1 - prepare::kGmfssPairFlows];
    auto at = find_name(engine.output_names(), name, cut ? "du flot" : "de la paire");
    if (!at) return std::unexpected(std::move(at.error()));
    if (seen[*at]) return bad(name);
    seen[*at] = true;
    const Shape want = !cut     ? output_shape_of(j, h, w)
                       : j == 0 ? planes_at(prepare::kGmfssMetricPlanes, h, w, 0)
                       : flow_j ? planes_at(kFlowPlanes, h, w, static_cast<int>((j - 1) % 3))
                                : planes_at(kImagePlanes, h, w, 0);
    if (engine.output_shape(*at) != want) return bad(name);
    if (!map.empty()) map[j] = *at;
  }
  return {};
}

std::expected<std::unique_ptr<GmfssPairEngine>, Refusal> GmfssPairEngine::load(
    nvinfer1::IRuntime& runtime, const std::filesystem::path& cache_dir, const GmfssFusedKey& key,
    const prepare::GmfssPairCut& cut, const std::shared_ptr<SharedActivations>& shared, bool feature_reuse) {
  if (key.engines.size() != 2) return refuse(RefusalCode::GraphInvalid, "GMFSS natif : clé invalide");
  std::unique_ptr<GmfssPairEngine> engine(new GmfssPairEngine());
  const int h = key.height;
  const int w = key.width;
  engine->height_ = h;
  engine->width_ = w;
  engine->feature_reuse_ = feature_reuse;
  auto full = TrtEngine::load(runtime, cache_dir / core::path_from_utf8(key.engines[0]), shared);
  if (!full) return std::unexpected(std::move(full.error()));
  auto flow = TrtEngine::load(runtime, cache_dir / core::path_from_utf8(key.engines[1]), shared);
  if (!flow) return std::unexpected(std::move(flow.error()));
  engine->full_ = std::move(*full);
  engine->flow_ = std::move(*flow);
  engine->contract_ = GmfssContract::of(*engine->full_);
  if (auto ok = check_piece(*engine->full_, h, w, nullptr, engine->at_); !ok)
    return std::unexpected(std::move(ok.error()));
  if (auto ok = check_piece(*engine->flow_, h, w, &cut, engine->flow_at_); !ok)
    return std::unexpected(std::move(ok.error()));
  const auto bytes = static_cast<std::size_t>(prepare::kGmfssMetricPlanes) * static_cast<std::size_t>(h) *
                     static_cast<std::size_t>(w) * 2;
  if (auto ok = cuda_check(cudaMalloc(&engine->metric_in_, bytes), "GMFSS natif : entrée du MetricNet");
      !ok) {
    engine->metric_in_ = nullptr;
    return std::unexpected(std::move(ok.error()));
  }
  return engine;
}

std::expected<std::unique_ptr<GmfssPairEngine>, Refusal> GmfssPairEngine::load_direct(
    std::span<const std::byte> pair, const prepare::GmfssPairNets& nets, int h, int w, cudaStream_t stream,
    bool feature_reuse, bool fast, int motion_height, int motion_width) {
  auto flow = GmflowPairFlowNet::create(pair, h, w, fast, motion_height, motion_width);
  // GMFlow rapide n'existe que sur Ada : ailleurs, le GMFlow natif ordinaire.
  if (!flow && fast) flow = GmflowPairFlowNet::create(pair, h, w, false, motion_height, motion_width);
  if (!flow) return std::unexpected(std::move(flow.error()));
  std::string error;
  auto net = GmfssPairNativeNet::create(nets, h, w, stream, error, false);
  if (!net) return refuse(RefusalCode::FormatUnsupported, "Paire GMFSS CUDA : " + error);
  auto engine = std::unique_ptr<GmfssPairEngine>(new GmfssPairEngine());
  engine->height_ = h;
  engine->width_ = w;
  engine->native_ = std::move(net);
  engine->gmflow_ = std::move(*flow);
  engine->feature_reuse_ = feature_reuse;
  std::iota(engine->at_.begin(), engine->at_.end(), std::size_t{0});
  engine->direct_ = true;
  engine->contract_.inputs = {"frames"};
  engine->contract_.input_shapes = {
      Shape{.dims = {1, 2 * kImagePlanes, 2 * std::int64_t{h}, 2 * std::int64_t{w}}}};
  engine->contract_.outputs.assign(kOutputNames.begin(), kOutputNames.end());
  for (std::size_t o = 0; o < kOutputs; ++o)
    engine->contract_.output_shapes.push_back(output_shape_of(o, h, w));
  const auto bytes = static_cast<std::size_t>(prepare::kGmfssMetricPlanes) * static_cast<std::size_t>(h) *
                     static_cast<std::size_t>(w) * sizeof(std::uint16_t);
  if (auto ok = cuda_check(cudaMalloc(&engine->metric_in_, bytes), "GMFSS CUDA : entrée du MetricNet"); !ok)
    return std::unexpected(std::move(ok.error()));
  engine->native_->trim();
  engine->native_on_ = true;
  return engine;
}

std::span<const std::string> GmfssPairEngine::input_names() const {
  return contract_.inputs;
}

std::span<const std::string> GmfssPairEngine::output_names() const {
  return contract_.outputs;
}

void GmfssPairEngine::drop_tensorrt() {
  if (!native_on_) return;
  full_.reset();
  if (gmflow_) flow_.reset();
}

std::span<const Tensor> GmfssPairEngine::take_right_features() {
  if (!std::exchange(reuse_next_, false) || right_features_.front().handle == 0) return {};
  return right_features_;
}

bool GmfssPairEngine::feature_already_bound(std::size_t output, const Tensor& tensor,
                                            std::span<const Tensor> reuse) const {
  for (std::size_t level = 0; level < reuse.size(); ++level) {
    if (output != at_[kFeature0 + level]) continue;
    const Tensor& from = reuse[level];
    return from.handle == tensor.handle && from.offset == tensor.offset && from.shape == tensor.shape &&
           from.type == tensor.type;
  }
  return false;
}

std::expected<void, Refusal> GmfssPairEngine::enqueue(cudaStream_t stream,
                                                      const std::shared_ptr<SharedActivations>& shared,
                                                      std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs,
                                                      std::span<const Tensor> reuse) {
  if (inputs.size() != 1 || outputs.size() != kOutputs)
    return refuse(RefusalCode::ShapeInvalid, "GMFSS natif : une entrée et quatorze sorties attendues");
  if (!native_on_) {
    KIRARI_TRACE("gmfss.paire.tensorrt");
    return full_->enqueue(stream, shared, inputs, outputs);
  }
  auto result = enqueue_native(stream, shared, inputs[0], outputs, gmflow_.get(), reuse);
  if (feature_reuse_) {
    right_features_ = {};
    if (result) {
      for (std::size_t level = 0; level < right_features_.size(); ++level)
        right_features_[level] = outputs[at_[kFeature1 + level]];
    }
  }
  return result;
}

std::expected<void, Refusal> GmfssPairEngine::enqueue_native(
    cudaStream_t stream, const std::shared_ptr<SharedActivations>& shared, const Tensor& frames,
    std::span<const Tensor> outputs, const GmflowPairFlowNet* gmflow, std::span<const Tensor> reuse) {
  // Les noyaux lisent et écrivent les plans sans autre garde : chaque tenseur à la forme de la paire entière.
  const auto matches = [](const Tensor& t, const Shape& shape) {
    return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
  };
  bool good = matches(frames, contract_.input_shapes[0]);
  for (std::size_t i = 0; i < outputs.size(); ++i)
    good = good && matches(outputs[i], contract_.output_shapes[i]);
  if (!good) return refuse(RefusalCode::ShapeInvalid, "GMFSS natif : forme d'entrée ou de sortie");
  const bool follows = !reuse.empty();
  const auto chain = [&](const GmflowPairFlowNet::State* state) -> std::expected<void, Refusal> {
    if (auto ok = enqueue_flow(stream, shared, frames, outputs, gmflow, follows, state); !ok) return ok;
    {
      KIRARI_TRACE("gmfss.paire.featurenet");
      if (auto ok = enqueue_piece(stream, GmfssPairNativeNet::kFeatureNet, frames, outputs, reuse); !ok)
        return ok;
    }
    KIRARI_TRACE("gmfss.paire.metricnet");
    return enqueue_piece(stream, GmfssPairNativeNet::kMetricNet, frames, outputs);
  };
  // Le flot de TensorRT a ses propres graphes, qu'une capture ne contient pas.
  if (gmflow == nullptr) return chain(nullptr);
  // L'état de GMFlow (A reprise, et où) entre dans la clé ; il avance comme si le travail avait été enfilé.
  const GmflowPairFlowNet::State state = gmflow->state(stream, follows);
  const FusedGraphs::Key key{fused_key(std::span(&frames, 1)), fused_key(outputs), fused_key(reuse),
                             static_cast<std::uintptr_t>(state.reuse_left) |
                                 static_cast<std::uintptr_t>(state.swapped) << 1U |
                                 static_cast<std::uintptr_t>(follows) << 2U};
  auto queued = graphs_.launch(stream, key, [&] { return chain(&state); });
  gmflow->commit(stream, state, queued.has_value());
  return queued;
}

std::expected<void, Refusal> GmfssPairEngine::enqueue_flow(cudaStream_t stream,
                                                           const std::shared_ptr<SharedActivations>& shared,
                                                           const Tensor& frames,
                                                           std::span<const Tensor> outputs,
                                                           const GmflowPairFlowNet* gmflow, bool follows,
                                                           const GmflowPairFlowNet::State* state) const {
  KIRARI_TRACE("gmfss.paire.gmflow");
  const auto out = [&](std::size_t o) -> const Tensor& { return outputs[at_[o]]; };
  if (gmflow != nullptr) {
    GmflowPairOutput views{
        .half = {fused_address(out(kHalf0)), fused_address(out(kHalf1))}, .flow = {}, .metric = metric_in_};
    for (std::size_t i = 0; i < views.flow.size(); ++i) views.flow[i] = fused_address(out(kMotion + i));
    return cuda_check(state != nullptr ? gmflow->record(stream, fused_address(frames), views, *state)
                                       : gmflow->run(stream, fused_address(frames), views, follows),
                      "GMFlow natif");
  }
  // Le flot écrit l'entrée du MetricNet, les deux premiers plans de chaque mouvement, half0 et half1.
  std::array<Tensor, kFlowOutputs> flow_out;
  flow_out[flow_at_[0]] = fused_tensor(reinterpret_cast<std::uintptr_t>(metric_in_), 0,
                                       prepare::kGmfssMetricPlanes, height_, width_);
  for (std::size_t i = 0; i < prepare::kGmfssPairFlows; ++i) {
    const Tensor& motion = out(kMotion + i);
    const auto level = static_cast<int>(i % 3);
    flow_out[flow_at_[1 + i]] = Tensor{.type = TensorType::F16,
                                       .shape = planes_at(kFlowPlanes, height_, width_, level),
                                       .handle = motion.handle,
                                       .offset = motion.offset};
  }
  flow_out[flow_at_[kFlowOutputs - 2]] = out(kHalf0);
  flow_out[flow_at_[kFlowOutputs - 1]] = out(kHalf1);
  return flow_->enqueue(stream, shared, std::span(&frames, 1), flow_out);
}

std::expected<void, Refusal> GmfssPairEngine::enqueue_piece(cudaStream_t stream, int piece,
                                                            const Tensor& frames,
                                                            std::span<const Tensor> outputs,
                                                            std::span<const Tensor> reuse) const {
  const auto out = [&](std::size_t o) -> const Tensor& { return outputs[at_[o]]; };
  if (piece == GmfssPairNativeNet::kMetricNet) {
    // Le MetricNet, qui écrit le troisième plan des mouvements.
    GmfssPairMotion motion;
    for (std::size_t i = 0; i < motion.motion.size(); ++i) motion.motion[i] = fused_address(out(kMotion + i));
    return cuda_check(native_->metric(stream, metric_in_, motion), "GMFSS natif : MetricNet");
  }
  // Le FeatureNet de chaque image (les trois premiers plans de frames, puis les trois suivants).
  const auto* images = static_cast<const std::uint8_t*>(fused_address(frames));
  const auto image_bytes = static_cast<std::size_t>(kImagePlanes) * 4U * static_cast<std::size_t>(height_) *
                           static_cast<std::size_t>(width_) * 2U;
  if (!reuse.empty()) {
    KIRARI_TRACE("gmfss.paire.featurenet.reprise");
    for (std::size_t level = 0; level < reuse.size(); ++level) {
      if (feature_already_bound(at_[kFeature0 + level], out(kFeature0 + level), reuse)) continue;
      const auto channels = static_cast<std::size_t>(kFeaturePlanes[level]);
      const auto size = channels * static_cast<std::size_t>(height_ >> level) *
                        static_cast<std::size_t>(width_ >> level) * sizeof(std::uint16_t);
      if (auto ok =
              cuda_check(cudaMemcpyAsync(fused_address(out(kFeature0 + level)), fused_address(reuse[level]),
                                         size, cudaMemcpyDeviceToDevice, stream),
                         "GMFSS natif : caractéristiques de la paire précédente");
          !ok)
        return ok;
    }
  }
  for (std::size_t side = reuse.empty() ? 0 : 1; side < 2; ++side) {
    GmfssPairFeatures levels;
    for (std::size_t j = 0; j < levels.levels.size(); ++j)
      levels.levels[j] = fused_address(out(kFeature0 + 3 * side + j));
    if (auto ok = cuda_check(native_->features(stream, images + side * image_bytes, levels),
                             "GMFSS natif : FeatureNet");
        !ok)
      return ok;
  }
  return {};
}

}  // namespace kirari::gpu::cuda
