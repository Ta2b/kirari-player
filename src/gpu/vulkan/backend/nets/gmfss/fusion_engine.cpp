#include "gpu/vulkan/backend/nets/gmfss/fusion_engine.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <tuple>

#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/gmfss.h"
#include "lower/graph.h"

namespace kirari::gpu::vk {

// --- Creation ---

std::expected<std::unique_ptr<GmfssFusionEngine>, Refusal> GmfssFusionEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const net::Target& target,
    const GmfssPiecesKey& key, Networks networks) {
  const lower::Graph& grid = networks.grid->net().graph();
  if (auto ok = check_gmfss_piece(
          grid, onnx::gmfss_piece(onnx::GmfssFusionPiece::Grid, networks.names, key.height, key.width));
      !ok)
    return std::unexpected(std::move(ok.error()));
  const auto by_pixel = [&](lower::TensorId id) { return gmfss_by_pixel(grid, id); };
  if (!std::ranges::all_of(std::span(grid.inputs).subspan(1), by_pixel))
    return refuse(RefusalCode::InputMismatch, "GMFSS fusion in pieces: features read in planes");
  auto splats = GmfssSplats::create(context, memory, key.height, key.width, by_pixel(grid.inputs[0]));
  if (!splats) return std::unexpected(std::move(splats.error()));
  auto ifnet = GmfssIfnet::create(context, memory, pipelines, target, key.height, key.width,
                                  std::move(networks.ifnet), (*splats)->time(), (*splats)->middle());
  if (!ifnet) return std::unexpected(std::move(ifnet.error()));
  std::unique_ptr<GmfssFusionEngine> engine(new GmfssFusionEngine(context, memory, pipelines));
  engine->splats_ = std::move(*splats);
  engine->ifnet_ = std::move(*ifnet);
  engine->grid_ = std::move(networks.grid);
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
  // The IFNet's layers are small, and each waits for the one before it: the splats of the features, which
  // need nothing from it, go beside them.
  auto recording = gmfss_recording(context_, memory_, [&](Recorder& r) -> Done {
    const bool apart = std::getenv("KIRARI_AB_APART") != nullptr;  // LAB
    if (!apart) r.beside(splats_->pieces(pipelines_, sides));
    if (auto ok = ifnet_->record_images(r, sides[0].image, sides[1].image); !ok) return ok;
    if (auto ok = ifnet_->record(r); !ok) return ok;
    if (apart) r.beside(splats_->pieces(pipelines_, sides));
    if (auto ok = r.settle(); !ok) return ok;
    return splats_->record_images(r, pipelines_, sides);
  });
  if (!recording) return std::unexpected(std::move(recording.error()));
  made->recording = std::move(*recording);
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

std::expected<void, Refusal> GmfssFusionEngine::enqueue(BackendQueue& queue, StageClock* clock,
                                                        std::span<const Tensor> inputs,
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
  {
    const StageClock::Scope timed(clock, "GMFSS fusion, IFNet and splats");
    if (auto ok = queue.submit(*steps->recording); !ok) return ok;
  }
  auto grid = grid_->net().recording(splats_->grid(), std::span(&*image, 1));
  if (!grid) return std::unexpected(grid.error());
  const StageClock::Scope timed(clock, "GMFSS fusion, grid");
  return queue.submit(**grid);
}

}  // namespace kirari::gpu::vk
