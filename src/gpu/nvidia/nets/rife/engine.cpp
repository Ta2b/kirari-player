// The fused RIFE engine of the CUDA backend (engine.h): its parts and their weights, what it lays out in the
// lane's shared area, the chain of launches. Reference: RIFE v4 (arXiv 2011.06294), the 4.22 lite and 4.25
// models.
#include "gpu/nvidia/nets/rife/engine.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <span>
#include <string>
#include <utility>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/nets/rife/image.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/tensor_access.h"

namespace kirari::gpu::cuda {

// --- Loading ---

RifeFusedEngine::RifeFusedEngine(const RifeFusedKey& key)
    : InterpolationEngine({.name = "fused RIFE",
                           .planes = kernels::kFusedInputPlanes,
                           .images = 2,
                           .height = key.height,
                           .width = key.width,
                           .inputs = {"input"},
                           .outputs = key.motion ? std::vector<std::string>{"flow", "mask"}
                                                 : std::vector<std::string>{"output"}}),
      plan_(key.plan),
      warp_(key.warp) {}

std::expected<std::unique_ptr<RifeFusedEngine>, Refusal> RifeFusedEngine::load(
    const RifeFusedKey& key, const std::vector<RifeNativePiece>& pieces,
    const std::shared_ptr<SharedActivations>& shared) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "CUDA RIFE: activation area missing");
  if (!kernels::rife_fused_size_valid(key.plan, key.height, key.width))
    return refuse(RefusalCode::ShapeInvalid, "CUDA RIFE: split or size outside the kernels");
  FusedScratch loading;
  if (auto ok = cuda_check(cudaStreamCreateWithFlags(&loading.stream, cudaStreamNonBlocking),
                           "CUDA RIFE: loading stream");
      !ok)
    return std::unexpected(std::move(ok.error()));
  std::unique_ptr<RifeFusedEngine> engine(new RifeFusedEngine(key));
  if (auto ok = engine->build(pieces, loading.stream); !ok) return std::unexpected(std::move(ok.error()));
  // The encoder has finished before anything else is written in the area.
  const std::int64_t tables =
      engine->lay_out({rife::table_scale(0), rife::table_scale(1), rife::table_scale(2)});
  if (auto ok = engine->spare_memory(tables); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = engine->try_out(shared, std::max(tables, engine->encoder_->workspace_bytes()), key.motion);
      !ok)
    return std::unexpected(std::move(ok.error()));
  return engine;
}

std::expected<void, Refusal> RifeFusedEngine::build(const std::vector<RifeNativePiece>& pieces,
                                                    cudaStream_t loading) {
  if (pieces.size() != static_cast<std::size_t>(plan_.blocks) + 1)
    return refuse(RefusalCode::FormatUnsupported, "CUDA RIFE: the encoder and one piece per block expected");
  cudaError_t error = cudaSuccess;
  frames_ = rife::Frames::create(height(), width(), error);
  if (!frames_) return not_made(error, "RIFE, images of a pair");
  encoder_ = rife::Encoder::create(pieces.front(), height(), width(), 1, loading, error);
  if (!encoder_) return not_made(error, "RIFE, encoder");
  for (const RifeNativePiece& piece : std::span(pieces).subspan(1))
    if (auto ok = add_block(piece, loading); !ok) return ok;
  // The weights are there before another lane launches the network.
  return cuda_check(cudaStreamSynchronize(loading), "CUDA RIFE: weights");
}

std::expected<void, Refusal> RifeFusedEngine::add_block(const RifeNativePiece& piece, cudaStream_t loading) {
  using Gives = rife::Head::Gives;
  const std::size_t k = blocks_.size();
  const int scale = plan_.reduce[k], before = k == 0 ? 0 : plan_.reduce[k - 1];
  const Gives gives = k + 1 == static_cast<std::size_t>(plan_.blocks) ? Gives::kMotion
                      : scale == before                               ? Gives::kAdded
                                                                      : Gives::kTables;
  const std::string name = std::format("RIFE, block {}", k);
  auto trunk =
      rife::Trunk::create(name, piece, gives, height() / (4 * scale), width() / (4 * scale), loading);
  if (!trunk) return std::unexpected(std::move(trunk.error()));
  cudaError_t error = cudaSuccess;
  auto glue = rife::Glue::create(piece.front(), scale, before, loading, error);
  if (!glue) return not_made(error, name + ", input");
  blocks_.push_back({.glue = std::move(glue), .trunk = std::move(*trunk)});
  return {};
}

std::expected<void, Refusal> RifeFusedEngine::spare_memory(std::int64_t tables) {
  Card card;
  if (auto ok = cuda_check(read_card(card), "CUDA RIFE: card"); !ok) return ok;
  // Every assembly reads the images. The last ones, at a quarter, a half and full size, start from the right,
  // from the left and from the right.
  const auto images = static_cast<std::int64_t>(Textures::stride(height(), width()) * sizeof(std::uint32_t) *
                                                rife::kTextures * 2);
  if (gains_back_and_forth(images, card.cache))
    for (std::size_t k = 0; k < blocks_.size(); ++k)
      if (plan_.reduce[k] < 8) blocks_[k].walk = {.parts = 4, .back = plan_.reduce[k] != 2};
  // By an instant, with the flow of the image and its mask. An L2 that holds it all sends little of it to the
  // memory: throwing dead lines away then costs more than it saves (docs/cuda-kernels.md, "What the L2
  // keeps").
  std::int64_t written = tables + static_cast<std::int64_t>(5 * plane());
  for (const Block& block : blocks_) written += block.trunk.written();
  if (written <= card.cache) return {};
  for (Block& block : blocks_)
    if (still_held(block.trunk.written(), card.cache)) block.trunk.throw_away();
  return {};
}

// --- The chain ---

std::expected<void, Refusal> RifeFusedEngine::chain(cudaStream_t stream, const Call& call) const {
  std::array<const rife::Frame*, 2> pair{};
  for (unsigned i = 0; i < pair.size(); ++i) {
    pair[i] = &frames_->at(ring().slot(call.pass, i));
    if (!ring().encodes(call.pass, i)) continue;
    if (auto ok = cuda_check(encoder_->run(stream, call.images[i], pair[i]->texels, call.area),
                             "native RIFE: encoder");
        !ok)
      return ok;
  }
  rife::Glue::Inputs glue{.a = pair[0],
                          .b = pair[1],
                          .time = time(call),
                          .tables = tables(call.area),
                          .dead = blocks_.back().trunk.spent()};  // at the instant before
  // What a first convolution leaves goes where the flow of the image will be: the last head then writes on
  // lines that the L2 holds, rather than have it send to the memory what nobody reads any more.
  void* const work = call.motion.flow;
  Dead read;  // by an assembly, of the block before
  for (std::size_t k = 0; k < blocks_.size(); ++k) {
    const Block& block = blocks_[k];
    glue.walk = block.walk;
    if (auto ok = cuda_check(block.glue->run(stream, glue, height(), width(), work), "native RIFE: assembly");
        !ok)
      return ok;
    if (auto ok =
            cuda_check(block.trunk.run(stream, work, read, glue.tables, call.motion), "native RIFE: block");
        !ok)
      return ok;
    glue.dead = block.trunk.spent();
    read = rife::read_once(glue.tables, rife::table_of(plan_.reduce[k]));
  }
  if (call.image == nullptr) return {};
  return cuda_check(rife::launch_image({.height = height(),
                                        .width = width(),
                                        .images = {call.images[0].planes, call.images[1].planes},
                                        .motion = call.motion,
                                        .window = call.window,
                                        .warp = warp_,
                                        .image = call.image},
                                       stream),
                    "native RIFE: image");
}

}  // namespace kirari::gpu::cuda
