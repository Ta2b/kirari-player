#include "gpu/vulkan/backend/nets/gmfss/pair_engine.h"

#include <algorithm>
#include <cstdint>
#include <format>
#include <tuple>
#include <utility>

#include "gpu/vulkan/backend/nets/gmfss/pieces.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/gmfss.h"

namespace kirari::gpu::vk {

// --- Creation ---

std::expected<std::unique_ptr<GmfssPairEngine>, Refusal> GmfssPairEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, int height, int width,
    Networks networks, std::unique_ptr<GmfssMotion> motion) {
  // The halved images stay in planes; the splats read the features by pixel.
  if (!gmfss_all_by_pixel(networks.encode->net().graph()))
    return refuse(RefusalCode::InputMismatch, "GMFSS pair in pieces: features written in planes");
  std::unique_ptr<GmfssPairEngine> engine(
      new GmfssPairEngine(context, memory, pipelines, height, width, std::move(networks), std::move(motion)));
  engine->name_tensors();
  pipelines.rehearse([&] { std::ignore = engine->make_steps({}); });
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
  GmfssPairTensors tensors{.halves = {io[0], io[1]}, .motions = {}};
  for (std::size_t side = 0; side < 2; ++side)
    std::copy_n(io.begin() + 2 + kernels::kGmfssLevels * side, kernels::kGmfssLevels,
                tensors.motions[side].begin());
  auto motion = gmfss_recording(context_, memory_,
                                [&](Recorder& r) { return motion_->record_motion(r, pipelines_, tensors); });
  if (!motion) return std::unexpected(std::move(motion.error()));
  auto metric = gmfss_recording(context_, memory_,
                                [&](Recorder& r) { return motion_->record_metric(r, pipelines_, tensors); });
  if (!metric) return std::unexpected(std::move(metric.error()));
  made->motion = std::move(*motion);
  made->metric = std::move(*metric);
  return made;
}

// --- Passes ---

Done GmfssPairEngine::encode(BackendQueue& queue, const BufferView& frames, std::size_t side,
                             const Image& image) {
  const auto& [half, feature, source2, source3] = image;
  const std::array inputs{gmfss_image_of(frames, side)};
  // In the order of onnx::gmfss_piece and of onnx::neuflow_piece.
  const auto normalized = motion_->normalized();
  const std::array outputs{feature, source2, source3, half, normalized.value_or(BufferView{})};
  if (auto ok = gmfss_submit(queue, *networks_.encode, inputs,
                             std::span(outputs).first(normalized ? outputs.size() : outputs.size() - 1));
      !ok)
    return ok;
  return motion_->encode(queue, half, side);
}

Done GmfssPairEngine::hand_over(BackendQueue& queue, const Image& from, const Image& to) {
  decltype(Handover::io) io{};
  std::ranges::copy(to, std::ranges::copy(from, io.begin()).out);
  Handover& set = handovers_.of(io, retired_);
  if (set.copies == nullptr) {
    auto copies = gmfss_recording(context_, memory_, [&](Recorder& r) {
      auto ok = motion_->record_handover(r);
      for (std::size_t i = 0; ok && i < from.size(); ++i)
        if (from[i] != to[i]) ok = r.copy(from[i], to[i]);
      return ok;
    });
    if (!copies) return std::unexpected(std::move(copies.error()));
    set.copies = std::move(*copies);
  }
  return queue.submit(*set.copies);
}

std::expected<void, Refusal> GmfssPairEngine::enqueue(BackendQueue& queue, StageClock* clock,
                                                      std::span<const Tensor> inputs,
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
  {
    const StageClock::Scope timed(clock, last ? "GMFSS pair, handover" : "GMFSS pair, first image");
    if (auto ok = last ? hand_over(queue, *last, image(0)) : encode(queue, *frames, 0, image(0)); !ok)
      return ok;
  }
  {
    const StageClock::Scope timed(clock, "GMFSS pair, image");
    if (auto ok = encode(queue, *frames, 1, image(1)); !ok) return ok;
  }
  if (auto ok = motion_->estimate(queue, clock); !ok) return ok;
  const StageClock::Scope timed(clock, "GMFSS pair, metric");
  if (auto ok = queue.submit(*steps->motion); !ok) return ok;
  if (auto ok = gmfss_submit(queue, *networks_.metric, std::array{motion_->metric_input()},
                             std::array{motion_->metric()});
      !ok)
    return ok;
  if (auto ok = queue.submit(*steps->metric); !ok) return ok;
  last_ = image(1);
  return {};
}

}  // namespace kirari::gpu::vk
