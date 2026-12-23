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
      warp_(key.warp),
      window_{.x = 0, .y = 0, .width = key.width, .height = key.height} {}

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
  if (!frames_) return rife::not_made(error, "RIFE, images of a pair");
  encoder_ = rife::Encoder::create(pieces.front(), height(), width(), 1, loading, error);
  if (!encoder_) return rife::not_made(error, "RIFE, encoder");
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
  if (!glue) return rife::not_made(error, name + ", input");
  blocks_.push_back({.glue = std::move(glue), .trunk = std::move(*trunk)});
  return {};
}

void RifeFusedEngine::set_window(const kernels::Window& window) {
  const bool inside = window.x >= 0 && window.y >= 0 && window.width >= 1 && window.height >= 1 &&
                      window.x + window.width <= width() && window.y + window.height <= height();
  window_ = inside ? window : kernels::Window{.x = 0, .y = 0, .width = width(), .height = height()};
}

std::uintptr_t RifeFusedEngine::variant() const {
  // Sixteen bits per field: the sizes are bounded by rife_fused_size_valid.
  const auto field = [](int v) { return static_cast<std::uintptr_t>(static_cast<std::uint16_t>(v)); };
  return field(window_.x) | field(window_.y) << 16U | field(window_.width) << 32U |
         field(window_.height) << 48U;
}

// --- The chain ---

std::expected<void, Refusal> RifeFusedEngine::chain(cudaStream_t stream, const Call& call) const {
  // The planes of the input (kernels/spec/rife.h): both images, then the instant.
  const auto* const in = static_cast<const std::byte*>(tensor_address(call.inputs[0]));
  const std::array images{in, in + 3 * plane()};
  std::array<const rife::Frame*, 2> pair{};
  for (unsigned i = 0; i < pair.size(); ++i) {
    pair[i] = &frames_->at(ring().slot(call.pass, i));
    if (!ring().encodes(call.pass, i)) continue;
    if (auto ok =
            cuda_check(encoder_->run(stream, images[i], pair[i]->texels, call.area), "native RIFE: encoder");
        !ok)
      return ok;
  }
  const rife::Glue::Inputs glue{
      .a = pair[0], .b = pair[1], .time = in + 6 * plane(), .tables = tables(call.area)};
  // What a first convolution leaves goes where the flow of the image will be: the last head then writes on
  // lines that the L2 holds, rather than have it send to the memory what nobody reads any more.
  void* const work = call.motion.flow;
  for (const Block& block : blocks_) {
    if (auto ok = cuda_check(block.glue->run(stream, glue, height(), width(), work), "native RIFE: assembly");
        !ok)
      return ok;
    if (auto ok = block.trunk.run(stream, work, glue.tables, call.motion); !ok) return ok;
  }
  if (call.image == nullptr) return {};
  return cuda_check(rife::launch_image({.height = height(),
                                        .width = width(),
                                        .images = {images[0], images[1]},
                                        .motion = call.motion,
                                        .window = window_,
                                        .warp = warp_,
                                        .image = call.image},
                                       stream),
                    "native RIFE: image");
}

}  // namespace kirari::gpu::cuda
