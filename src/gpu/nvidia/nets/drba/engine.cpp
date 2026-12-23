// The fused DistilDRBA engine of the CUDA backend (engine.h): its parts and their weights, what it lays out
// in the lane's shared area, the chain of launches. Reference: DistilDRBA v2 lite
// (kernels/spec/distil_drba.h).
#include "gpu/nvidia/nets/drba/engine.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <string>
#include <utility>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/drba/end.h"
#include "gpu/nvidia/nets/rife/image.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/tensor_access.h"

namespace kirari::gpu::cuda {

// --- Loading ---

DrbaFusedEngine::DrbaFusedEngine(const DrbaFusedKey& key)
    : InterpolationEngine({.name = "fused DistilDRBA",
                           .planes = kernels::kDrbaFusedInputPlanes,
                           .images = drba::kImages,
                           .height = key.height,
                           .width = key.width,
                           .inputs = {"pair01", "pair12"},
                           .outputs = {"out"}}),
      plan_(key.plan) {}

std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> DrbaFusedEngine::load(
    const DrbaFusedKey& key, std::span<const RifeNativePiece> pieces,
    const std::shared_ptr<SharedActivations>& shared) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "CUDA DistilDRBA: activation area missing");
  if (!kernels::drba_fused_size_valid(key.plan, key.height, key.width))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("CUDA DistilDRBA: size {}×{} outside the plan", key.width, key.height));
  FusedScratch loading;
  if (auto ok = cuda_check(cudaStreamCreateWithFlags(&loading.stream, cudaStreamNonBlocking),
                           "CUDA DistilDRBA: loading stream");
      !ok)
    return std::unexpected(std::move(ok.error()));
  std::unique_ptr<DrbaFusedEngine> engine(new DrbaFusedEngine(key));
  if (auto ok = engine->build(pieces, loading.stream); !ok) return std::unexpected(std::move(ok.error()));
  // The encoder has finished before anything else is written in the area. The motion is what the player asks
  // for.
  const auto scale = [&key](int k) { return kernels::drba_fused_reduce(key.plan, k); };
  const std::int64_t tables = engine->lay_out({scale(0), scale(1), scale(2)});
  if (auto ok = engine->try_out(shared, std::max(tables, engine->encoder_->workspace_bytes()), true); !ok)
    return std::unexpected(std::move(ok.error()));
  return engine;
}

std::expected<void, Refusal> DrbaFusedEngine::build(std::span<const RifeNativePiece> pieces,
                                                    cudaStream_t loading) {
  if (pieces.size() != kernels::kDrbaFusedBlocks + 1)
    return refuse(RefusalCode::FormatUnsupported,
                  "CUDA DistilDRBA: the encoder and one piece per block expected");
  const int t = plan_.tail;
  cudaError_t error = cudaSuccess;
  frames_ = drba::Frames::create(height() / t, width() / t, error);
  if (!frames_) return rife::not_made(error, "DistilDRBA, images of a trio");
  encoder_ = rife::Encoder::create(pieces.front(), height() / t, width() / t, t, loading, error);
  if (!encoder_) return rife::not_made(error, "DistilDRBA, encoder");
  for (int k = 0; k < kernels::kDrbaFusedBlocks; ++k) {
    using Gives = rife::Head::Gives;
    const RifeNativePiece& piece = pieces[static_cast<std::size_t>(k) + 1];
    const std::string name = std::format("DistilDRBA, block {}", k);
    // After the first layer, then after the second one, each of stride 2.
    const int scale = 2 * kernels::drba_fused_reduce(plan_, k);
    auto trunk =
        rife::Trunk::create(name, piece, k + 1 < kernels::kDrbaFusedBlocks ? Gives::kTables : Gives::kFlow,
                            height() / (2 * scale), width() / (2 * scale), loading);
    if (!trunk) return std::unexpected(std::move(trunk.error()));
    auto glue = drba::Glue::create(piece.front(), k, height() / scale, width() / scale, loading, error);
    if (!glue) return rife::not_made(error, name + ", input");
    blocks_.push_back({.glue = std::move(glue), .trunk = std::move(*trunk)});
  }
  // The weights are there before another lane launches the network.
  return cuda_check(cudaStreamSynchronize(loading), "CUDA DistilDRBA: weights");
}

// --- The chain ---

std::expected<void, Refusal> DrbaFusedEngine::chain(cudaStream_t stream, const Call& call) const {
  // The planes of an input (kernels/spec/distil_drba.h): two images, then the instant.
  const auto* const pair01 = static_cast<const std::byte*>(tensor_address(call.inputs[0]));
  const auto* const pair12 = static_cast<const std::byte*>(tensor_address(call.inputs[1]));
  const std::array images{pair01, pair01 + 3 * plane(), pair12 + 3 * plane()};
  const std::byte* const time = pair01 + 6 * plane();
  drba::Glue::Trio trio{};
  for (unsigned i = 0; i < trio.size(); ++i) {
    trio[i] = &frames_->at(ring().slot(call.pass, i));
    if (!ring().encodes(call.pass, i)) continue;
    if (auto ok = cuda_check(encoder_->run(stream, images[i], trio[i]->texels, call.area),
                             "native DistilDRBA: encoder");
        !ok)
      return ok;
  }
  const rife::Tables given = tables(call.area);
  // As in RIFE's engine, what a first convolution leaves goes where the flow of the image will be.
  void* const work = call.motion.flow;
  for (const Block& block : blocks_) {
    if (call.pass.encode != rife::Ring::Encode::kNone)
      if (auto ok = cuda_check(block.glue->prepare(stream, trio), "native DistilDRBA: fixed part of a block");
          !ok)
        return ok;
    if (auto ok = cuda_check(block.glue->run(stream, trio, time, given, work), "native DistilDRBA: assembly");
        !ok)
      return ok;
    if (auto ok = block.trunk.run(stream, work, given, call.motion); !ok) return ok;
  }
  if (auto ok = cuda_check(drba::launch_end({.flow = given.flow[rife::kFlowTables - 1],
                                             .mask = given.mask,
                                             .scale = plan_.tail,
                                             .motion = call.motion},
                                            stream),
                           "native DistilDRBA: motion");
      !ok || call.image == nullptr)
    return ok;
  return cuda_check(rife::launch_image({.height = height(),
                                        .width = width(),
                                        .images = {images[1], images[0], images[2]},
                                        .time = time,
                                        .motion = call.motion,
                                        .window = {.x = 0, .y = 0, .width = width(), .height = height()},
                                        .image = call.image},
                                       stream),
                    "native DistilDRBA: image");
}

}  // namespace kirari::gpu::cuda
