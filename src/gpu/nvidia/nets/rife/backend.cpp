// Sections: RIFE input and measurements; Fused RIFE.
//
// RIFE in the CUDA backend: input filled (rife_input, then its instant alone by rife_time, the next pairs
// without the mesh by rife_pair), cropping of the output (rife_crop, from the contract) and measurements of a
// pair (scores_start, scores_take).

#include "gpu/nvidia/backend.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cuda.h>
#include <format>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "core/utf8_path.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/rife/engine.h"
#include "gpu/nvidia/nets/rife/kernels.h"
#include "gpu/nvidia/tensor_access.h"
#include "kernels/ref/half.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/rife.h"
#include "onnx/model_source.h"
#include "onnx/rife_native.h"
#include "onnx/rife_split.h"
#include "onnx/sha256.h"

// --- RIFE input and measurements ---

namespace kirari::gpu::cuda {
namespace {}  // namespace

std::expected<void, Refusal> CudaBackend::rife_input(const Tensor& a, const Tensor& b, float t,
                                                     const Tensor& input) {
  return fill_rife(a, b, t, input, true, "rife_input");
}

std::expected<void, Refusal> CudaBackend::rife_pair(const Tensor& a, const Tensor& b, float t,
                                                    const Tensor& input) {
  return fill_rife(a, b, t, input, false, "rife_pair");
}

std::expected<void, Refusal> CudaBackend::fill_rife(const Tensor& a, const Tensor& b, float t,
                                                    const Tensor& input, bool mesh, const char* op) {
  if (!fp16_planes(a, 3) || !fp16_planes(b, 3) || a.shape.dims != b.shape.dims) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("{} : deux images RGB FP16 de même taille attendues", op));
  }
  const std::int64_t planes = input.shape.dims[1];
  if (!kernels::is_rife_input_planes(planes) || !fp16_planes(input, planes) ||
      !kernels::rife_fits(width_of(a), height_of(a), width_of(input), height_of(input))) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("{} : tenseur FP16 1×(11 ou 7)×H×W attendu, H et W multiples de {} "
                              "et au moins {}×{}",
                              op, kernels::kRifeAlign, height_of(a), width_of(a)));
  }
  // The window is read on the tensor: the padding multiple depends on the model (spec/rife.h).
  const kernels::RifeGeometry g =
      kernels::rife_window(width_of(a), height_of(a), width_of(input), height_of(input));
  if (!(t > 0.0F && t < 1.0F)) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("{} : instant {} hors de ]0, 1[", op, t));
  }
  if (auto ok = bind(); !ok) return ok;
  const RifeInputParams params{.a = tensor_address(a),
                               .b = tensor_address(b),
                               .width = g.width,
                               .height = g.height,
                               .padded_width = g.padded_width,
                               .padded_height = g.padded_height,
                               .left = g.left,
                               .top = g.top,
                               .black = 0.0F,  // the chain ingests in limited range: black is 0
                               .time = t,
                               .input = tensor_address(input),
                               .planes = static_cast<int>(planes),
                               .mesh = mesh};
  if (auto ok = order({a.handle, b.handle}, {input.handle}); !ok) return ok;
  // The instant's plane is rewritten entirely: nothing left to set again for this input.
  const std::uintptr_t key = input.handle + input.offset;
  std::erase_if(stale_times_, [key](const StaleTime& stale) { return stale.key == key; });
  // The image's window in this input, which fused RIFE's final warp does not leave.
  std::erase_if(rife_windows_, [key](const RifeWindow& known) { return known.key == key; });
  if (rife_windows_.size() >= kStaleTimes) rife_windows_.erase(rife_windows_.begin());
  rife_windows_.push_back(
      {.key = key, .window = {.x = g.left, .y = g.top, .width = g.width, .height = g.height}});
  GpuTiming& timing = stage("entrée de RIFE");
  timing.begin(stream_);
  auto launched =
      cuda_check(launch_rife_input(params, stream_), mesh ? "rife_input<<<>>>" : "rife_pair<<<>>>");
  timing.end(stream_);
  return launched;
}

void CudaBackend::note_rife_reader(const Tensor& input, bool compact) {
  const std::uintptr_t key = input.handle + input.offset;
  const auto found = std::ranges::find(compact_rife_inputs_, key);
  if (compact && found == compact_rife_inputs_.end()) {
    if (compact_rife_inputs_.size() >= 8) compact_rife_inputs_.erase(compact_rife_inputs_.begin());
    compact_rife_inputs_.push_back(key);
  } else if (!compact && found != compact_rife_inputs_.end()) {
    compact_rife_inputs_.erase(found);
  }
}

void CudaBackend::forget_rife_input(std::uintptr_t key) {
  std::erase(compact_rife_inputs_, key);
  std::erase_if(rife_windows_, [key](const RifeWindow& known) { return known.key == key; });
  std::erase_if(stale_times_, [key](const StaleTime& stale) { return stale.key == key; });
}

std::expected<void, Refusal> CudaBackend::restore_rife_times(std::span<const Tensor> inputs) {
  for (const Tensor& input : inputs) {
    const std::uintptr_t key = input.handle + input.offset;
    const auto found = std::ranges::find(stale_times_, key, &StaleTime::key);
    if (found == stale_times_.end()) continue;
    const StaleTime stale = *found;
    stale_times_.erase(found);
    const CUresult set =
        cuMemsetD16Async(static_cast<CUdeviceptr>(stale.plane), stale.half, stale.count, stream_);
    if (set != CUDA_SUCCESS)
      return refuse(RefusalCode::VendorCallFailed,
                    std::format("cuMemsetD16Async : erreur {}", static_cast<int>(set)));
  }
  return {};
}

std::expected<void, Refusal> CudaBackend::rife_time(const Tensor& input, float t) {
  const std::int64_t planes = input.shape.dims[1];
  if (!kernels::is_rife_input_planes(planes) || !fp16_planes(input, planes)) {
    return refuse(RefusalCode::ShapeInvalid, "rife_time : tenseur FP16 1×(11 ou 7)×H×W attendu");
  }
  if (!(t > 0.0F && t < 1.0F)) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("rife_time : instant {} hors de ]0, 1[", t));
  }
  if (auto ok = bind(); !ok) return ok;
  if (auto ok = order({input.handle}, {input.handle}); !ok) return ok;
  // Only the instant's plane changes: the images and the mesh stay those of rife_input. A 16-bit memset of
  // the plane, without a kernel, with the same rounding as __float2half_rn.
  const std::size_t plane =
      static_cast<std::size_t>(width_of(input)) * static_cast<std::size_t>(height_of(input));
  const CUdeviceptr time_plane =
      input.handle + input.offset + std::size_t{kernels::kRifeChannelTime} * plane * sizeof(std::uint16_t);
  // Fused RIFE only reads element 0 of the plane: one half instead of a whole plane.
  const bool compact =
      std::ranges::find(compact_rife_inputs_, input.handle + input.offset) != compact_rife_inputs_.end();
  const std::uint16_t half = kernels::ref::float_to_half(t);
  GpuTiming& timing = stage("entrée de RIFE");
  timing.begin(stream_);
  const CUresult set = cuMemsetD16Async(time_plane, half, compact ? 1 : plane, stream_);
  timing.end(stream_);
  if (set != CUDA_SUCCESS)
    return refuse(RefusalCode::VendorCallFailed,
                  std::format("cuMemsetD16Async : erreur {}", static_cast<int>(set)));
  // Compact, the rest of the plane keeps the previous instant: a whole engine that reads this input
  // afterwards will have it set again (restore_rife_times).
  const std::uintptr_t key = input.handle + input.offset;
  std::erase_if(stale_times_, [key](const StaleTime& stale) { return stale.key == key; });
  if (compact) {
    if (stale_times_.size() >= kStaleTimes) {
      // The oldest is not forgotten with its plane half written: set again at once, on this lane, for a whole
      // engine that would still read this input.
      const StaleTime oldest = stale_times_.front();
      stale_times_.erase(stale_times_.begin());
      const std::array writes{oldest.handle};
      if (auto ok = order(std::span<const std::uintptr_t>{}, writes); !ok) return ok;
      if (const CUresult reset =
              cuMemsetD16Async(static_cast<CUdeviceptr>(oldest.plane), oldest.half, oldest.count, stream_);
          reset != CUDA_SUCCESS)
        return refuse(RefusalCode::VendorCallFailed,
                      std::format("cuMemsetD16Async : erreur {}", static_cast<int>(reset)));
    }
    stale_times_.push_back(
        {.key = key, .handle = input.handle, .plane = time_plane, .count = plane, .half = half});
  }
  return {};
}

std::expected<void, Refusal> CudaBackend::rife_crop(const Tensor& padded, const Tensor& out) {
  if (!fp16_planes(padded, 3) || !fp16_planes(out, 3)) {
    return refuse(RefusalCode::ShapeInvalid, "rife_crop : tenseurs RGB FP16 attendus");
  }
  if (!kernels::rife_fits(width_of(out), height_of(out), width_of(padded), height_of(padded))) {
    return refuse(
        RefusalCode::ShapeInvalid,
        std::format("rife_crop : sortie de RIFE {}×{} trop petite ou hors des multiples de {} pour {}×{}",
                    height_of(padded), width_of(padded), kernels::kRifeAlign, height_of(out), width_of(out)));
  }
  const kernels::RifeGeometry g =
      kernels::rife_window(width_of(out), height_of(out), width_of(padded), height_of(padded));
  if (auto ok = bind(); !ok) return ok;
  const RifeCropParams params{.padded = tensor_address(padded),
                              .padded_width = g.padded_width,
                              .padded_height = g.padded_height,
                              .left = g.left,
                              .top = g.top,
                              .width = g.width,
                              .height = g.height,
                              .out = tensor_address(out)};
  if (auto ok = order({padded.handle}, {out.handle}); !ok) return ok;
  GpuTiming& timing = stage("recadrage de RIFE");
  timing.begin(stream_);
  auto launched = cuda_check(launch_rife_crop(params, stream_), "rife_crop<<<>>>");
  timing.end(stream_);
  return launched;
}

std::expected<PairScores, Refusal> CudaBackend::scores_now(const Tensor& a, const Tensor& b) {
  // Its own location, outside the ring of tickets: an immediate measurement does not expire any measurement
  // in flight (DistilDRBA's two tickets after a skipped frame, then SPAN's tile check).
  PairRead& slot = pair_reads_[kPendingReadbacks];
  if (auto ok = pair_launch(slot, a, b); !ok) return std::unexpected(std::move(ok.error()));
  return pair_read(slot);
}

std::expected<std::uint64_t, Refusal> CudaBackend::scores_start(const Tensor& a, const Tensor& b) {
  const std::uint64_t ticket = pair_tickets_ + 1;
  PairRead& slot = pair_reads_[ticket % kPendingReadbacks];
  if (auto ok = pair_launch(slot, a, b); !ok) return std::unexpected(std::move(ok.error()));
  pair_tickets_ = ticket;
  slot.ticket = ticket;
  return ticket;
}

std::expected<PairScores, Refusal> CudaBackend::scores_take(std::uint64_t ticket) {
  PairRead& slot = pair_reads_[ticket % kPendingReadbacks];
  if (ticket == 0 || slot.ticket != ticket)
    return refuse(RefusalCode::SequenceOrder, std::format("scores_take : ticket {} périmé", ticket));
  auto scores = pair_read(slot);
  if (scores) slot.ticket = 0;
  return scores;
}

// The place of the blocks' difference, taken at first need and taken again at a larger size. Refused, the
// measurement is done without it: count zero, SPAN's tiles cannot be redone; the error is read here,
// otherwise the next launch's cudaGetLastError would take it as its own. cudaFree and cudaFreeHost wait for
// the device: a copy in flight on the old place finishes first.
void CudaBackend::reserve_blocks(PairRead& slot, std::size_t count) {
  slot.blocks_count = 0;
  if (slot.blocks_room < count) {
    if (slot.blocks_device != nullptr) cudaFree(slot.blocks_device);
    if (slot.blocks_host != nullptr) cudaFreeHost(slot.blocks_host);
    slot.blocks_device = nullptr;
    slot.blocks_host = nullptr;
    slot.blocks_room = 0;
    const std::size_t bytes = count * sizeof(unsigned int);
    if (cudaMalloc(reinterpret_cast<void**>(&slot.blocks_device), bytes) != cudaSuccess ||
        cudaMallocHost(reinterpret_cast<void**>(&slot.blocks_host), bytes) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return;  // what was taken is returned at the next call
    }
    slot.blocks_room = count;
  }
  slot.blocks_count = count;
}

// The place of each block's sums (KIRARI_AB_ORDERED_REDUCTIONS), like reserve_blocks; null if refused.
float* CudaBackend::reserve_partials(PairRead& slot, std::size_t count) {
  if (slot.partials_room < count) {
    if (slot.partials_device != nullptr) cudaFree(slot.partials_device);
    slot.partials_device = nullptr;
    slot.partials_room = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&slot.partials_device), count * sizeof(float)) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      slot.partials_device = nullptr;
      return nullptr;
    }
    slot.partials_room = count;
  }
  return slot.partials_device;
}

std::expected<void, Refusal> CudaBackend::pair_launch(PairRead& slot, const Tensor& a, const Tensor& b) {
  if (!fp16_planes(a, 3) || !fp16_planes(b, 3) || a.shape.dims != b.shape.dims) {
    return refuse(RefusalCode::ShapeInvalid, "scores_start : deux images RGB FP16 de même taille attendues");
  }
  std::expected<void, Refusal> ready = bind();
  if (ready) ready = reserve_readback(slot, sizeof(PairSums));
  const auto blocks_of = [](int side) {
    return static_cast<std::uint32_t>((side + kernels::kHeldBlock - 1) / kernels::kHeldBlock);
  };
  slot.blocks_x = blocks_of(width_of(a));
  const std::size_t blocks = std::size_t{slot.blocks_x} * blocks_of(height_of(a));
  if (ready) reserve_blocks(slot, blocks);
  float* const partials = ready && ordered_reductions_ ? reserve_partials(slot, blocks) : nullptr;
  // The stream orders the locations: an expired ticket is no longer read back, nothing needs waiting for.
  if (ready) ready = order({a.handle, b.handle}, {reinterpret_cast<std::uintptr_t>(slot.device)});
  if (ready)
    ready = cuda_check(cudaMemsetAsync(slot.device, 0, sizeof(PairSums), stream_), "cudaMemsetAsync");
  if (ready) {
    const PairDiffParams params{.a = tensor_address(a),
                                .b = tensor_address(b),
                                .width = width_of(a),
                                .height = height_of(a),
                                .levels = pair_levels_,  // the range of the last ingested source
                                .kr = pair_k_.kr,        // and its matrix
                                .kb = pair_k_.kb,
                                .total = &slot.device->total,
                                .worst = &slot.device->worst,
                                .blocks = slot.blocks_count > 0 ? slot.blocks_device : nullptr,
                                .partials = partials};
    GpuTiming& timing = stage("mesures de la paire");
    timing.begin(stream_);
    ready = cuda_check(launch_pair_diff(params, stream_), "pair_diff<<<>>>");
    timing.end(stream_);
  }
  if (ready) {
    ready =
        cuda_check(cudaMemcpyAsync(slot.host, slot.device, sizeof(PairSums), cudaMemcpyDeviceToHost, stream_),
                   "cudaMemcpyAsync");
  }
  if (ready && slot.blocks_count > 0) {
    ready =
        cuda_check(cudaMemcpyAsync(slot.blocks_host, slot.blocks_device,
                                   slot.blocks_count * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream_),
                   "cudaMemcpyAsync");
  }
  if (ready) ready = cuda_check(cudaEventRecord(slot.done, stream_), "cudaEventRecord");
  if (!ready) return ready;
  slot.area = static_cast<double>(width_of(a)) * static_cast<double>(height_of(a));
  slot.levels = pair_levels_;
  return {};
}

std::expected<PairScores, Refusal> CudaBackend::pair_read(const PairRead& slot) {
  // Intended host wait: the decision to launch RIFE depends on this pair (kernels/spec/detect.h). It only
  // covers the measurement, not what the stream has received since.
  if (auto ok = wait_event(slot.done); !ok) return std::unexpected(std::move(ok.error()));
  // Σ |ΔY| × (8-bit step / 255) over RIFE's filled area, with the measurement's stride as for the worst block
  // (kernels::pair_scene_score).
  const double scene = kernels::pair_scene_score(slot.host->total, slot.levels, slot.area);
  PairScores scores{
      .scene_score = scene, .worst_block = slot.host->worst, .identical = slot.host->total == 0.0};
  if (slot.blocks_count > 0) {
    scores.blocks.assign(slot.blocks_host, slot.blocks_host + slot.blocks_count);
    scores.blocks_x = slot.blocks_x;
  }
  return scores;
}

}  // namespace kirari::gpu::cuda

// --- Fused RIFE ---

// Fused RIFE in the CUDA backend (kernels/spec/rife_fused.h): "building" a ".rifefused" manifest returns an
// artifact without building anything; "loading" reads the weights of the pieces it names back into the native
// network and runs a check of the whole chain. A refusal here sends the chain to Vulkan (chain_setup.cpp):
// the original ONNX is never touched.

namespace kirari::gpu::cuda {
namespace {

RifeFusedKey rife_key(const onnx::RifeFusedManifest& manifest) {
  return {.height = manifest.height,
          .width = manifest.width,
          .motion = manifest.output == onnx::RifeFusedOutput::Motion,
          .warp = manifest.output == onnx::RifeFusedOutput::ImageCubic ? kernels::RifeWarp::CatmullRom
                                                                       : kernels::RifeWarp::Bilinear,
          .plan = manifest.plan};
}

// The layers of the encoder and the blocks, read from the ONNX pieces the manifest names (4.25 lite weights
// already permuted), checked by their fingerprint.
std::expected<std::vector<RifeNativePiece>, Refusal> native_pieces(const std::filesystem::path& manifest_path,
                                                                   const onnx::RifeFusedManifest& manifest) {
  std::vector<RifeNativePiece> pieces;
  for (std::size_t i = 0; i < manifest.pieces.size(); ++i) {
    const std::filesystem::path onnx = manifest_path.parent_path() / core::path_from_utf8(manifest.pieces[i]);
    if (i < manifest.digests.size()) {
      auto sha = onnx::sha256_file_known(onnx);
      if (!sha) return std::unexpected(std::move(sha.error()));
      if (*sha != manifest.digests[i])
        return refuse(RefusalCode::ModelUnreadable,
                      std::format("RIFE natif : {} a changé", manifest.pieces[i]));
    }
    auto bytes = onnx::read_onnx_bytes(onnx);
    if (!bytes) return std::unexpected(std::move(bytes.error()));
    auto layers = onnx::rife_native_layers(*bytes);
    if (!layers) return std::unexpected(std::move(layers.error()));
    const int in = i == 0 ? 3 : kernels::rife_fused_block_channels(static_cast<int>(i) - 1);
    const int out = i == 0 ? kernels::kFusedEncodePlanes / 2 : kernels::kFusedOutChannels;
    if (auto ok = onnx::rife_native_check(*layers, in, out); !ok)
      return std::unexpected(std::move(ok.error()));
    RifeNativePiece& piece = pieces.emplace_back();
    for (onnx::RifeNativeLayer& layer : *layers) {
      piece.push_back(RifeNativeConv{.transposed = layer.transposed,
                                     .cin = layer.cin,
                                     .cout = layer.cout,
                                     .stride = layer.stride,
                                     .weights = std::move(layer.weights),
                                     .bias = std::move(layer.bias),
                                     .slope = std::move(layer.slope),
                                     .scale = std::move(layer.scale)});
    }
  }
  return pieces;
}

}  // namespace

std::expected<Artifact, Refusal> CudaBackend::build_rife_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                               Progress& progress) {
  auto manifest = onnx::load_rife_manifest(model.onnx_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  const Shape expected{.dims = {1, kernels::kFusedInputPlanes, h, w}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected)) {
    return refuse(
        RefusalCode::ShapeInvalid,
        std::format("RIFE fusionné : forme fixe 1×11×{}×{} (celle du manifeste) attendue, demandée {}", h, w,
                    shape_text(shapes)));
  }
  if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "RIFE fusionné annulé");
  return Artifact{.cache_key = std::format("{}{}", kRifeCudaArtifact, model.sha256), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> CudaBackend::load_rife_cuda(const Artifact& artifact) {
  auto manifest = onnx::load_rife_manifest(artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  auto pieces = native_pieces(artifact.path, *manifest);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  auto engine = RifeFusedEngine::load(rife_key(*manifest), *pieces, arena());
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info, std::format("RIFE CUDA direct : {}×{}, {} blocs", manifest->width,
                                         manifest->height, manifest->plan.blocks));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<void, Refusal> CudaBackend::enqueue_rife_fused(RifeFusedEngine& engine,
                                                             std::span<const Tensor> inputs,
                                                             std::span<Tensor> outputs) {
  // A refusal before the chain does not leave this call's announcement to the next one.
  if (auto ok = bind(); !ok) {
    engine.drop_hint();
    return ok;
  }
  // The chain reads the input, writes the outputs, the activation zone and its own context.
  const std::shared_ptr<SharedActivations>& zone = arena();
  if (auto ok = order_engine(&engine, inputs, outputs, false); !ok) {
    engine.drop_hint();
    return ok;
  }
  const Shape shape = engine.input_shape();
  // The final warp does not leave the image: its window, known from rife_input; otherwise the tensor.
  const std::uintptr_t key = inputs.empty() ? 0 : inputs[0].handle + inputs[0].offset;
  const auto known = std::ranges::find(rife_windows_, key, &RifeWindow::key);
  engine.set_window(known != rife_windows_.end() ? known->window : kernels::Window{});
  GpuTiming& timing = stage_named("moteur RIFE fusionné {}×{}", shape.dims[3], shape.dims[2]);
  role(Role::Interpolation).begin(stream_);
  timing.begin(stream_);
  auto queued = engine.enqueue(stream_, zone, inputs, outputs);
  timing.end(stream_);
  role(Role::Interpolation).end(stream_);
  if (std::string notice = engine.take_notice(); !notice.empty())
    log(BackendLogLevel::Warn, std::format("RIFE fusionné {}×{} : {}", shape.dims[3], shape.dims[2], notice));
  return queued;
}

}  // namespace kirari::gpu::cuda
