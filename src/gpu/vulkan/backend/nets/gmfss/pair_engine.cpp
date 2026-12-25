#include "gpu/vulkan/backend/nets/gmfss/pair_engine.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <format>
#include <system_error>
#include <tuple>
#include <utility>

#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_choice.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/gmfss.h"
#include "lower/graph.h"
#include "onnx/gmfss_fused.h"

namespace kirari::gpu::vk {
namespace {

using onnx::GmfssPiece;

constexpr std::string_view kKeyPrefix = "gmfss-pair-vk:";
constexpr VkDeviceSize kHalf = 2;

std::size_t index_of(GmfssPiece piece) {
  return static_cast<std::size_t>(piece);
}

VkDeviceSize bytes_of_shape(const Shape& shape) {
  VkDeviceSize bytes = kHalf;
  for (const std::int64_t d : shape.dims) bytes *= static_cast<VkDeviceSize>(d);
  return bytes;
}

// A piece as onnx::gmfss_piece cuts it: its tensors by name and shape, in FP16.
std::expected<void, Refusal> check_piece(const lower::Graph& graph, const onnx::SplitPiece& want) {
  const auto same = [&](const std::vector<lower::TensorId>& got, const std::vector<onnx::SplitTensor>& list) {
    return std::ranges::equal(got, list, [&](lower::TensorId id, const onnx::SplitTensor& t) {
      const lower::Tensor& tensor = graph.tensors[id];
      return tensor.name == t.name && tensor.type == lower::DataType::F16 &&
             std::ranges::equal(tensor.dims, t.dims);
    });
  };
  if (same(graph.inputs, want.inputs) && same(graph.outputs, want.outputs)) return {};
  return refuse(RefusalCode::InputMismatch,
                std::format("GMFSS pair in pieces: \"{}\" has other tensors than expected", want.name));
}

}  // namespace

// --- Key ---

std::string gmfss_pair_artifact_key(const GmfssPairKey& key) {
  std::string text = std::format("{}{}x{}:", kKeyPrefix, key.width, key.height);
  for (std::size_t i = 0; i < key.artifacts.size(); ++i) {
    if (i > 0) text += '|';
    text += key.artifacts[i];
  }
  return text;
}

std::optional<GmfssPairKey> gmfss_pair_artifact_key_parse(std::string_view text) {
  if (!text.starts_with(kKeyPrefix)) return std::nullopt;
  text.remove_prefix(kKeyPrefix.size());
  const std::size_t x = text.find('x');
  const std::size_t colon = text.find(':');
  if (x == std::string_view::npos || colon == std::string_view::npos || x > colon) return std::nullopt;
  const std::string_view ws = text.substr(0, x);
  const std::string_view hs = text.substr(x + 1, colon - x - 1);
  GmfssPairKey key;
  if (std::from_chars(ws.data(), ws.data() + ws.size(), key.width).ec != std::errc{} ||
      std::from_chars(hs.data(), hs.data() + hs.size(), key.height).ec != std::errc{} ||
      !onnx::gmfss_fusion_size_valid(key.height, key.width))
    return std::nullopt;
  text.remove_prefix(colon + 1);
  while (!text.empty()) {
    const std::size_t bar = text.find('|');
    key.artifacts.emplace_back(text.substr(0, bar));
    if (bar == std::string_view::npos) break;
    text.remove_prefix(bar + 1);
  }
  if (key.artifacts.size() != onnx::kGmfssPieces) return std::nullopt;
  return key;
}

// --- Creation ---

template <class Record>
std::expected<std::unique_ptr<Recording>, Refusal> GmfssPairEngine::recorded(const Record& record) {
  auto recorder = Recorder::begin(context_, memory_);
  if (!recorder) return std::unexpected(std::move(recorder.error()));
  if (auto ok = record(*recorder); !ok) return std::unexpected(ok.error());
  return recorder->finish();
}

std::expected<std::unique_ptr<GmfssPairEngine>, Refusal> GmfssPairEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const DeviceProfile& profile,
    const GmfssPairKey& key, std::vector<std::unique_ptr<VulkanEngine>> pieces, const GmflowNet& net) {
  if (!onnx::gmfss_fusion_size_valid(key.height, key.width) || pieces.size() != onnx::kGmfssPieces)
    return refuse(RefusalCode::ShapeInvalid, "GMFSS pair in pieces: size or number of pieces");
  for (const GmfssPiece piece : {GmfssPiece::Encode, GmfssPiece::Mask, GmfssPiece::Metric}) {
    if (auto ok = check_piece(pieces[index_of(piece)]->net().graph(),
                              onnx::gmfss_piece(piece, key.height, key.width));
        !ok)
      return std::unexpected(std::move(ok.error()));
  }
  std::unique_ptr<GmfssPairEngine> engine(new GmfssPairEngine(context, memory, pipelines));
  engine->pieces_ = std::move(pieces);
  engine->height_ = key.height;
  engine->width_ = key.width;
  engine->inputs_ = {"frames"};
  const auto output = [&](std::string name, std::int64_t planes, int level) {
    engine->outputs_.push_back(std::move(name));
    engine->shapes_.push_back({.dims = {1, planes, key.height >> level, key.width >> level}});
  };
  for (int side = 0; side < 2; ++side) output(std::format("half{}", side), kernels::kGmfssImagePlanes, 0);
  for (int side = 0; side < 2; ++side) {
    output(std::format("feature{}_1", side), kernels::kGmfssFeaturePlanes, 0);
    for (int level = 2; level <= kernels::kGmfssLevels; ++level)
      output(std::format("source{}_{}", side, level), kernels::gmfss_warped_channels(level), level - 1);
  }
  for (int side = 0; side < 2; ++side)
    for (int level = 1; level <= kernels::kGmfssLevels; ++level)
      output(std::format("motion{}_{}", side, level), kernels::kGmfssMotionChannels, level - 1);

  const auto by_pixel = [&](GmfssPiece piece) {
    const lower::Graph& graph = engine->pieces_[index_of(piece)]->net().graph();
    return graph.tensors[graph.inputs[0]].layout == lower::Layout::Nhwc16;
  };
  auto chosen = choose_flow(context, memory, pipelines, profile, net, key.height, key.width,
                            {.mask = by_pixel(GmfssPiece::Mask), .metric = by_pixel(GmfssPiece::Metric)});
  if (!chosen) return std::unexpected(std::move(chosen.error()));
  engine->flow_ = std::move(chosen->flow);
  engine->flow_kernels_ = std::move(chosen->kernels);
  const auto flow_part = [&](std::size_t part) {
    return engine->recorded([&](Recorder& r) { return engine->flow_->record_flow(r, pipelines, part); });
  };
  // The first pair would ask the driver for the pipelines one after the other.
  pipelines.rehearse([&] {
    for (std::size_t part = 0; part < GmfssFlow::kFlowParts; ++part) std::ignore = flow_part(part);
    std::ignore = engine->make_steps(std::array<BufferView, 1 + kOutputs>{});
  });
  for (std::size_t part = 0; part < GmfssFlow::kFlowParts; ++part) {
    auto recording = flow_part(part);
    if (!recording) return std::unexpected(std::move(recording.error()));
    engine->flow_parts_[part] = std::move(*recording);
  }
  return engine;
}

GmfssPairEngine::~GmfssPairEngine() = default;

std::expected<std::unique_ptr<GmfssPairEngine::Steps>, Refusal> GmfssPairEngine::make_steps(
    std::span<const BufferView> io) {
  auto made = std::make_unique<Steps>();
  std::ranges::copy(io, made->io.begin());
  const std::span<const BufferView> outputs = io.subspan(1);
  GmfssFlow::Tensors tensors{.halves = {outputs[kHalf0], outputs[kHalf1]}, .motions = {}};
  for (std::size_t side = 0; side < 2; ++side)
    std::ranges::copy(outputs.subspan(kMotions + 3 * side, 3), tensors.motions[side].begin());
  auto motion = recorded([&](Recorder& r) { return flow_->record_motion(r, pipelines_, tensors); });
  if (!motion) return std::unexpected(std::move(motion.error()));
  auto metric = recorded([&](Recorder& r) { return flow_->record_metric(r, pipelines_, tensors); });
  if (!metric) return std::unexpected(std::move(metric.error()));
  made->motion = std::move(*motion);
  made->metric = std::move(*metric);
  return made;
}

// --- Passes ---

Done GmfssPairEngine::submit(BackendQueue& queue, GmfssPiece piece, std::span<const BufferView> inputs,
                             std::span<const BufferView> outputs) {
  auto recording = pieces_[index_of(piece)]->net().recording(inputs, outputs);
  if (!recording) return std::unexpected(recording.error());
  return queue.submit(**recording);
}

std::expected<void, Refusal> GmfssPairEngine::enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs) {
  steps_.forget_destroyed(retired_);
  if (inputs.size() != 1 || outputs.size() != kOutputs)
    return refuse(RefusalCode::InputMismatch, "GMFSS pair: one input and fourteen outputs expected");
  std::array<BufferView, 1 + kOutputs> io{};
  const auto take = [&](std::size_t at, const Tensor& t, const Shape& shape, std::string_view name) -> Done {
    if (t.type != TensorType::F16 || !(t.shape == shape) || t.handle == 0)
      return refuse(RefusalCode::InputMismatch, std::format("GMFSS pair: {} of an unexpected shape", name));
    io[at] = {.buffer = detail::to_buffer(t.handle), .offset = t.offset, .size = bytes_of_shape(shape)};
    return {};
  };
  const Shape frames{
      .dims = {1, kernels::kGmfssFramePlanes, 2 * std::int64_t{height_}, 2 * std::int64_t{width_}}};
  if (auto ok = take(0, inputs[0], frames, inputs_[0]); !ok) return ok;
  for (std::size_t i = 0; i < kOutputs; ++i)
    if (auto ok = take(1 + i, outputs[i], shapes_[i], outputs_[i]); !ok) return ok;

  Steps* steps = steps_.find(io);
  if (steps == nullptr) {
    auto made = make_steps(io);
    if (!made) return std::unexpected(std::move(made.error()));
    steps = steps_.keep(std::move(*made), retired_);
  }
  const std::span<const BufferView> outs = std::span(io).subspan(1);
  const auto feature = [&](std::size_t side, std::size_t level) {
    return outs[kFeatures + 3 * side + level];
  };
  // In the order of onnx::gmfss_piece.
  const std::array encoded{feature(0, 0),
                           feature(1, 0),
                           feature(0, 1),
                           feature(1, 1),
                           feature(0, 2),
                           feature(1, 2),
                           outs[kHalf0],
                           outs[kHalf1],
                           flow_->features_quarter(),
                           flow_->features_eighth()};
  if (auto ok = submit(queue, GmfssPiece::Encode, std::span(io).first(1), encoded); !ok) return ok;
  for (const std::unique_ptr<Recording>& part : flow_parts_)
    if (auto ok = queue.submit(*part); !ok) return ok;
  if (auto ok = submit(queue, GmfssPiece::Mask, std::array{flow_->mask_input()}, std::array{flow_->mask()});
      !ok)
    return ok;
  if (auto ok = queue.submit(*steps->motion); !ok) return ok;
  if (auto ok =
          submit(queue, GmfssPiece::Metric, std::array{flow_->metric_input()}, std::array{flow_->metric()});
      !ok)
    return ok;
  return queue.submit(*steps->metric);
}

}  // namespace kirari::gpu::vk
