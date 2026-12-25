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

std::size_t index_of(GmfssPiece piece) {
  return static_cast<std::size_t>(piece);
}

}  // namespace

// --- Creation ---

std::expected<std::unique_ptr<GmfssPairEngine>, Refusal> GmfssPairEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const DeviceProfile& profile,
    const GmfssPiecesKey& key, std::vector<std::unique_ptr<VulkanEngine>> pieces, const GmflowNet& net) {
  if (pieces.size() != onnx::kGmfssPieces)
    return refuse(RefusalCode::ShapeInvalid, "GMFSS pair in pieces: number of pieces");
  for (const GmfssPiece piece :
       {GmfssPiece::Encode, GmfssPiece::Backbone, GmfssPiece::Mask, GmfssPiece::Metric}) {
    if (auto ok = check_gmfss_piece(pieces[index_of(piece)]->net().graph(),
                                    onnx::gmfss_piece(piece, key.height, key.width));
        !ok)
      return std::unexpected(std::move(ok.error()));
  }
  std::unique_ptr<GmfssPairEngine> engine(new GmfssPairEngine(context, memory, pipelines));
  engine->pieces_ = std::move(pieces);
  engine->height_ = key.height;
  engine->width_ = key.width;
  engine->name_tensors();
  const auto graph_of = [&](GmfssPiece piece) -> const lower::Graph& {
    return engine->pieces_[index_of(piece)]->net().graph();
  };
  // The halved images stay in planes; the kernels of the flow, then the splats, read the features by pixel.
  const auto features_by_pixel = [](const lower::Graph& graph) {
    return std::ranges::all_of(graph.outputs, [&](lower::TensorId id) {
      return graph.tensors[id].dims[1] == kernels::kGmfssImagePlanes || gmfss_by_pixel(graph, id);
    });
  };
  if (!features_by_pixel(graph_of(GmfssPiece::Encode)) || !features_by_pixel(graph_of(GmfssPiece::Backbone)))
    return refuse(RefusalCode::InputMismatch, "GMFSS pair in pieces: features written in planes");
  const auto input_by_pixel = [&](GmfssPiece piece) {
    return gmfss_by_pixel(graph_of(piece), graph_of(piece).inputs[0]);
  };
  auto chosen =
      choose_flow(context, memory, pipelines, profile, net, key.height, key.width,
                  {.mask = input_by_pixel(GmfssPiece::Mask), .metric = input_by_pixel(GmfssPiece::Metric)});
  if (!chosen) return std::unexpected(std::move(chosen.error()));
  engine->flow_ = std::move(chosen->flow);
  engine->flow_kernels_ = std::move(chosen->kernels);
  const auto flow_part = [&](std::size_t part) {
    return gmfss_recording(context, memory,
                           [&](Recorder& r) { return engine->flow_->record_flow(r, pipelines, part); });
  };
  // The first pair would ask the driver for the pipelines one after the other.
  pipelines.rehearse([&] {
    for (std::size_t part = 0; part < GmfssFlow::kFlowParts; ++part) std::ignore = flow_part(part);
    std::ignore = engine->make_steps({});
  });
  for (std::size_t part = 0; part < GmfssFlow::kFlowParts; ++part) {
    auto recording = flow_part(part);
    if (!recording) return std::unexpected(std::move(recording.error()));
    engine->flow_parts_[part] = std::move(*recording);
  }
  return engine;
}

GmfssPairEngine::~GmfssPairEngine() = default;

void GmfssPairEngine::name_tensors() {
  inputs_ = {"frames"};
  const auto output = [&](std::string name, std::int64_t planes, int level) {
    outputs_.push_back(std::move(name));
    shapes_.push_back({.dims = {1, planes, height_ >> level, width_ >> level}});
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
}

std::expected<std::unique_ptr<GmfssPairEngine::Steps>, Refusal> GmfssPairEngine::make_steps(
    const decltype(Steps::io)& io) {
  auto made = std::make_unique<Steps>();
  made->io = io;
  GmfssFlow::Tensors tensors{.halves = {io[0], io[1]}, .motions = {}};
  for (std::size_t side = 0; side < 2; ++side)
    std::copy_n(io.begin() + 2 + kernels::kGmfssLevels * side, kernels::kGmfssLevels,
                tensors.motions[side].begin());
  auto motion = gmfss_recording(context_, memory_,
                                [&](Recorder& r) { return flow_->record_motion(r, pipelines_, tensors); });
  if (!motion) return std::unexpected(std::move(motion.error()));
  auto metric = gmfss_recording(context_, memory_,
                                [&](Recorder& r) { return flow_->record_metric(r, pipelines_, tensors); });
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

Done GmfssPairEngine::encode(BackendQueue& queue, const BufferView& frames, std::size_t side,
                             const Image& image) {
  const auto& [half, feature, source2, source3] = image;
  // In the order of onnx::gmfss_piece.
  if (auto ok = submit(queue, GmfssPiece::Encode, std::array{gmfss_image_of(frames, side)},
                       std::array{feature, source2, source3, half, flow_->normalized()});
      !ok)
    return ok;
  return submit(queue, GmfssPiece::Backbone, std::array{flow_->normalized()},
                std::array{gmfss_image_of(flow_->features_quarter(), side),
                           gmfss_image_of(flow_->features_eighth(), side)});
}

Done GmfssPairEngine::hand_over(BackendQueue& queue, const Image& from, const Image& to) {
  decltype(Handover::io) io{};
  std::ranges::copy(to, std::ranges::copy(from, io.begin()).out);
  Handover& set = handovers_.of(io, retired_);
  if (set.copies == nullptr) {
    auto copies = gmfss_recording(context_, memory_, [&](Recorder& r) {
      auto ok = flow_->record_handover(r);
      for (std::size_t i = 0; ok && i < from.size(); ++i)
        if (from[i] != to[i]) ok = r.copy(from[i], to[i]);
      return ok;
    });
    if (!copies) return std::unexpected(std::move(copies.error()));
    set.copies = std::move(*copies);
  }
  return queue.submit(*set.copies);
}

std::expected<void, Refusal> GmfssPairEngine::enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs) {
  steps_.forget_destroyed(retired_);
  handovers_.forget_destroyed(retired_);
  // Nothing is left to the next pair if this one stops on the way.
  std::optional<Image> last = std::exchange(last_, std::nullopt);
  if (!std::exchange(follows_, false) ||
      (last && std::ranges::any_of(*last, [&](const BufferView& view) { return steps_.gone(view); })))
    last.reset();

  if (inputs.size() != 1 || outputs.size() != kOutputs)
    return refuse(RefusalCode::InputMismatch, "GMFSS pair: one input and fourteen outputs expected");
  const Shape frames_shape{
      .dims = {1, kernels::kGmfssFramePlanes, 2 * std::int64_t{height_}, 2 * std::int64_t{width_}}};
  const auto frames = gmfss_view(inputs[0], frames_shape, inputs_[0]);
  if (!frames) return std::unexpected(frames.error());
  std::array<BufferView, kOutputs> outs{};
  for (std::size_t i = 0; i < outs.size(); ++i) {
    auto view = gmfss_view(outputs[i], shapes_[i], outputs_[i]);
    if (!view) return std::unexpected(std::move(view.error()));
    outs[i] = *view;
  }

  decltype(Steps::io) io{outs[kHalf0], outs[kHalf1]};
  std::ranges::copy(std::span(outs).subspan(kMotions), io.begin() + 2);
  Steps* steps = steps_.find(io);
  if (steps == nullptr) {
    auto made = make_steps(io);
    if (!made) return std::unexpected(std::move(made.error()));
    steps = steps_.keep(std::move(*made), retired_);
  }
  const auto image = [&](std::size_t side) {
    Image of{outs[kHalf0 + side]};
    std::ranges::copy(
        std::span(outs).subspan(kFeatures + kernels::kGmfssLevels * side, kernels::kGmfssLevels),
        of.begin() + 1);
    return of;
  };
  // The first image before the second, whose tensors may still hold what the first one takes over.
  if (auto ok = last ? hand_over(queue, *last, image(0)) : encode(queue, *frames, 0, image(0)); !ok)
    return ok;
  if (auto ok = encode(queue, *frames, 1, image(1)); !ok) return ok;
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
  if (auto ok = queue.submit(*steps->metric); !ok) return ok;
  last_ = image(1);
  return {};
}

}  // namespace kirari::gpu::vk
