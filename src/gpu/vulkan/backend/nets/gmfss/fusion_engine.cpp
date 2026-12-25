#include "gpu/vulkan/backend/nets/gmfss/fusion_engine.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <format>
#include <tuple>

#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/gmfss.h"
#include "lower/graph.h"

namespace kirari::gpu::vk {
namespace {

using onnx::GmfssFusionPiece;

std::size_t index_of(GmfssFusionPiece piece) {
  return static_cast<std::size_t>(piece);
}

}  // namespace

// --- Creation ---

std::expected<std::unique_ptr<GmfssFusionEngine>, Refusal> GmfssFusionEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const GmfssPiecesKey& key,
    const onnx::GmfssFusionTensors& names, std::vector<std::unique_ptr<VulkanEngine>> pieces) {
  if (pieces.size() != onnx::kGmfssFusionPieces)
    return refuse(RefusalCode::ShapeInvalid, "GMFSS fusion in pieces: number of pieces");
  for (const GmfssFusionPiece piece : {GmfssFusionPiece::Middle, GmfssFusionPiece::Grid}) {
    if (auto ok = check_gmfss_piece(pieces[index_of(piece)]->net().graph(),
                                    onnx::gmfss_piece(piece, names, key.height, key.width));
        !ok)
      return std::unexpected(std::move(ok.error()));
  }
  const lower::Graph& grid = pieces[index_of(GmfssFusionPiece::Grid)]->net().graph();
  const auto by_pixel = [&](lower::TensorId id) { return gmfss_by_pixel(grid, id); };
  if (!std::ranges::all_of(std::span(grid.inputs).subspan(1), by_pixel))
    return refuse(RefusalCode::InputMismatch, "GMFSS fusion in pieces: features read in planes");
  auto splats = GmfssSplats::create(context, memory, key.height, key.width, by_pixel(grid.inputs[0]));
  if (!splats) return std::unexpected(std::move(splats.error()));
  std::unique_ptr<GmfssFusionEngine> engine(new GmfssFusionEngine(context, memory, pipelines));
  engine->pieces_ = std::move(pieces);
  engine->splats_ = std::move(*splats);
  engine->name_tensors(key.height, key.width);
  // The first image would ask the driver for the pipelines one after the other.
  pipelines.rehearse([&] {
    std::ignore = engine->instant();
    std::ignore = engine->make_steps(std::array<BufferView, kInputs>{});
  });
  engine->instants_.clear();
  return engine;
}

GmfssFusionEngine::~GmfssFusionEngine() = default;

void GmfssFusionEngine::name_tensors(int height, int width) {
  const auto input = [&](std::string name, std::int64_t planes, int level) {
    inputs_.push_back(std::move(name));
    shapes_.push_back({.dims = {1, planes, height >> level, width >> level}});
  };
  for (int side = 0; side < 2; ++side) {
    input(std::format("half{}", side), kernels::kGmfssImagePlanes, 0);
    input(std::format("feature{}_1", side), kernels::kGmfssFeaturePlanes, 0);
    for (int level = 2; level <= kernels::kGmfssLevels; ++level)
      input(std::format("source{}_{}", side, level), kernels::gmfss_warped_channels(level), level - 1);
    for (int level = 1; level <= kernels::kGmfssLevels; ++level)
      input(std::format("motion{}_{}", side, level), kernels::kGmfssMotionChannels, level - 1);
  }
  outputs_ = {"out"};
  shapes_.push_back(
      {.dims = {1, kernels::kGmfssImagePlanes, 2 * std::int64_t{height}, 2 * std::int64_t{width}}});
}

std::expected<std::unique_ptr<GmfssFusionEngine::Steps>, Refusal> GmfssFusionEngine::make_steps(
    std::span<const BufferView> io) {
  auto made = std::make_unique<Steps>();
  std::ranges::copy(io, made->io.begin());
  std::array<GmfssSplats::Side, 2> sides{};
  for (std::size_t side = 0; side < 2; ++side) {
    const std::span<const BufferView> own = io.subspan(side * kSide, kSide);
    sides[side].image = own[kHalf];
    std::ranges::copy(own.subspan(kFeatures, GmfssSplats::kLevels), sides[side].features.begin());
    std::ranges::copy(own.subspan(kMotions, GmfssSplats::kLevels), sides[side].motions.begin());
  }
  auto splats =
      gmfss_recording(context_, memory_, [&](Recorder& r) { return splats_->record(r, pipelines_, sides); });
  if (!splats) return std::unexpected(std::move(splats.error()));
  made->splats = std::move(*splats);
  return made;
}

// --- Passes ---

std::expected<Recording*, Refusal> GmfssFusionEngine::instant() {
  const std::array word{std::bit_cast<std::uint32_t>(instant_)};
  auto chosen = std::ranges::find_if(instants_, [](const auto& recording) { return recording->idle(); });
  if (chosen == instants_.end() && instants_.size() < kMaxInstants) {
    auto made = gmfss_recording(context_, memory_, [&](Recorder& r) -> Done {
      auto t = r.parameter(word[0]);
      if (!t) return std::unexpected(t.error());
      return splats_->record_instant(r, pipelines_, *t);
    });
    if (!made) return std::unexpected(std::move(made.error()));
    instants_.push_back(std::move(*made));
    return instants_.back().get();
  }
  if (chosen == instants_.end()) {
    chosen = instants_.begin();
    if (auto ok = context_.wait_on_host((*chosen)->last_run()); !ok) return std::unexpected(ok.error());
  }
  std::rotate(chosen, chosen + 1, instants_.end());
  if (auto ok = instants_.back()->set_parameters(word); !ok) return std::unexpected(ok.error());
  return instants_.back().get();
}

Done GmfssFusionEngine::submit(BackendQueue& queue, GmfssFusionPiece piece,
                               std::span<const BufferView> inputs, const BufferView& output) {
  auto recording = pieces_[index_of(piece)]->net().recording(inputs, std::span(&output, 1));
  if (!recording) return std::unexpected(recording.error());
  return queue.submit(**recording);
}

std::expected<void, Refusal> GmfssFusionEngine::enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                                        std::span<const Tensor> outputs) {
  steps_.forget_destroyed(retired_);
  if (inputs.size() != kInputs || outputs.size() != 1)
    return refuse(RefusalCode::InputMismatch, "GMFSS fusion: fourteen inputs and one output expected");
  std::array<BufferView, kInputs> io{};
  for (std::size_t i = 0; i < kInputs; ++i) {
    auto view = gmfss_view(inputs[i], shapes_[i], inputs_[i]);
    if (!view) return std::unexpected(std::move(view.error()));
    io[i] = *view;
  }
  const auto image = gmfss_view(outputs[0], shapes_.back(), outputs_[0]);
  if (!image) return std::unexpected(image.error());

  Steps* steps = steps_.find(io);
  if (steps == nullptr) {
    auto made = make_steps(io);
    if (!made) return std::unexpected(std::move(made.error()));
    steps = steps_.keep(std::move(*made), retired_);
  }
  const auto time = instant();
  if (!time) return std::unexpected(time.error());
  if (auto ok = queue.submit(**time); !ok) return ok;
  const std::array halves{io[kHalf], io[kSide + kHalf], splats_->time()};
  if (auto ok = submit(queue, GmfssFusionPiece::Middle, halves, splats_->middle()); !ok) return ok;
  if (auto ok = queue.submit(*steps->splats); !ok) return ok;
  return submit(queue, GmfssFusionPiece::Grid, splats_->grid(), *image);
}

}  // namespace kirari::gpu::vk
