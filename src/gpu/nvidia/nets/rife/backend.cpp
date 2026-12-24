// Sections: RIFE input and measurements; Fused RIFE; Queue.
//
// RIFE in the CUDA backend: input filled (rife_input, then its instant alone by rife_time, the next pairs
// without the mesh by rife_pair; or its frames left where they are by rife_frames), cropping of the output
// (rife_crop, from the contract) and measurements of a pair (scores_start, scores_take).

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

#include "core/sha256.h"
#include "core/utf8_path.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/native_piece.h"
#include "gpu/nvidia/nets/rife/engine.h"
#include "gpu/nvidia/nets/rife/kernels.h"
#include "gpu/nvidia/tensor_access.h"
#include "kernels/ref/half.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/rife.h"
#include "onnx/model_source.h"
#include "onnx/rife_native.h"
#include "onnx/rife_split.h"

// --- RIFE input and measurements ---

namespace kirari::gpu::cuda {
namespace {

// The place of the frames a and b in input, or why op refuses them.
std::expected<kernels::RifeGeometry, Refusal> rife_place(const Tensor& a, const Tensor& b, float t,
                                                         const Tensor& input, const char* op) {
  if (!fp16_planes(a, 3) || !fp16_planes(b, 3) || a.shape.dims != b.shape.dims) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("{}: two RGB FP16 frames of the same size expected", op));
  }
  const std::int64_t planes = input.shape.dims[1];
  if (!kernels::is_rife_input_planes(planes) || !fp16_planes(input, planes) ||
      !kernels::rife_fits(width_of(a), height_of(a), width_of(input), height_of(input))) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("{}: FP16 tensor 1×(11 or 7)×H×W expected, H and W multiples of {} "
                              "and at least {}×{}",
                              op, kernels::kRifeAlign, height_of(a), width_of(a)));
  }
  if (!(t > 0.0F && t < 1.0F)) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("{}: instant {} outside ]0, 1[", op, t));
  }
  // The window is read on the tensor: the padding multiple depends on the model (spec/rife.h).
  return kernels::rife_window(width_of(a), height_of(a), width_of(input), height_of(input));
}

rife::Filled filled(const kernels::RifeGeometry& g, const std::array<Tensor, 2>& frames = {}) {
  return {.window = {.x = g.left, .y = g.top, .width = g.width, .height = g.height}, .frames = frames};
}

}  // namespace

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
  const auto place = rife_place(a, b, t, input, op);
  if (!place) return std::unexpected(place.error());
  if (auto ok = bind(); !ok) return ok;
  const RifeInputParams params{.a = tensor_address(a),
                               .b = tensor_address(b),
                               .width = place->width,
                               .height = place->height,
                               .padded_width = place->padded_width,
                               .padded_height = place->padded_height,
                               .left = place->left,
                               .top = place->top,
                               .black = 0.0F,  // the chain ingests in limited range: black is 0
                               .time = t,
                               .input = tensor_address(input),
                               .planes = static_cast<int>(input.shape.dims[1]),
                               .mesh = mesh};
  if (auto ok = order({a.handle, b.handle}, {input.handle}); !ok) return ok;
  keep_rife_input(input, filled(*place));
  GpuTiming& timing = stage("RIFE input");
  timing.begin(stream_);
  auto launched =
      cuda_check(launch_rife_input(params, stream_), mesh ? "rife_input<<<>>>" : "rife_pair<<<>>>");
  timing.end(stream_);
  return launched;
}

std::expected<void, Refusal> CudaBackend::rife_frames(const Tensor& a, const Tensor& b, float t,
                                                      const Tensor& input) {
  const auto place = rife_place(a, b, t, input, "rife_frames");
  if (!place) return std::unexpected(place.error());
  // The encoder reads the pixels of a frame by twos, along the rows and the columns.
  if (place->width % 2 != 0 || place->height % 2 != 0)
    return refuse(RefusalCode::FormatUnsupported,
                  std::format("rife_frames: odd size {}×{}", place->width, place->height));
  if (!keep_rife_input(input, filled(*place, {a, b})))
    return refuse(RefusalCode::FormatUnsupported, "rife_frames: too many inputs at once");
  return rife_time(input, t);
}

bool CudaBackend::keep_rife_input(const Tensor& input, const rife::Filled& filled) {
  const std::uintptr_t key = input.handle + input.offset;
  std::erase_if(rife_inputs_, [key](const RifeInput& known) { return known.key == key; });
  if (rife_inputs_.size() >= kRifeInputs) {
    const auto whole =
        std::ranges::find_if(rife_inputs_, [](const RifeInput& known) { return !known.filled.in_place(); });
    if (whole == rife_inputs_.end()) return false;
    rife_inputs_.erase(whole);
  }
  rife_inputs_.push_back({.key = key, .filled = filled});
  return true;
}

// An input that loses one of its frames keeps an empty window: the next enqueue refuses it.
void CudaBackend::forget_rife_input(std::uintptr_t memory) {
  std::erase_if(rife_inputs_, [memory](const RifeInput& known) { return known.key == memory; });
  for (RifeInput& known : rife_inputs_)
    if (std::ranges::contains(known.filled.frames, memory, &Tensor::handle)) known.filled.window = {};
}

std::expected<void, Refusal> CudaBackend::rife_time(const Tensor& input, float t) {
  const std::int64_t planes = input.shape.dims[1];
  if (!kernels::is_rife_input_planes(planes) || !fp16_planes(input, planes)) {
    return refuse(RefusalCode::ShapeInvalid, "rife_time: FP16 tensor 1×(11 or 7)×H×W expected");
  }
  if (!(t > 0.0F && t < 1.0F)) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("rife_time: instant {} outside ]0, 1[", t));
  }
  if (auto ok = bind(); !ok) return ok;
  if (auto ok = order({input.handle}, {input.handle}); !ok) return ok;
  // Only the instant changes: the images and the mesh stay those of rife_input. Of its plane, the engines
  // read the first value (nets/rife/interpolation.h): one half, set without a kernel, with the same rounding
  // as __float2half_rn. The others keep the instant before.
  const std::size_t plane =
      static_cast<std::size_t>(width_of(input)) * static_cast<std::size_t>(height_of(input));
  const CUdeviceptr time =
      input.handle + input.offset + std::size_t{kernels::kRifeChannelTime} * plane * sizeof(std::uint16_t);
  GpuTiming& timing = stage("RIFE input");
  timing.begin(stream_);
  const CUresult set = cuMemsetD16Async(time, kernels::ref::float_to_half(t), 1, stream_);
  timing.end(stream_);
  if (set != CUDA_SUCCESS)
    return refuse(RefusalCode::VendorCallFailed,
                  std::format("cuMemsetD16Async: error {}", static_cast<int>(set)));
  return {};
}

std::expected<void, Refusal> CudaBackend::rife_crop(const Tensor& padded, const Tensor& out) {
  if (!fp16_planes(padded, 3) || !fp16_planes(out, 3)) {
    return refuse(RefusalCode::ShapeInvalid, "rife_crop: RGB FP16 tensors expected");
  }
  if (!kernels::rife_fits(width_of(out), height_of(out), width_of(padded), height_of(padded))) {
    return refuse(
        RefusalCode::ShapeInvalid,
        std::format("rife_crop: RIFE output {}×{} too small or outside the multiples of {} for {}×{}",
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
  GpuTiming& timing = stage("RIFE crop");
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
    return refuse(RefusalCode::SequenceOrder, std::format("scores_take: ticket {} stale", ticket));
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
    return refuse(RefusalCode::ShapeInvalid, "scores_start: two RGB FP16 frames of the same size expected");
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
    GpuTiming& timing = stage("pair measurements");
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
  // Each piece is a file of the manifest's folder, checked by its fingerprint: nothing unchecked is loaded.
  if (manifest.digests.size() != manifest.pieces.size())
    return refuse(RefusalCode::ModelUnreadable, "native RIFE: one fingerprint per piece expected");
  for (std::size_t i = 0; i < manifest.pieces.size(); ++i) {
    const std::filesystem::path name = core::path_from_utf8(manifest.pieces[i]);
    if (name.empty() || name.has_parent_path() || name.is_absolute() || name == "." || name == "..")
      return refuse(RefusalCode::ModelUnreadable,
                    std::format("native RIFE: piece {} outside the manifest's folder", manifest.pieces[i]));
    const std::filesystem::path onnx = manifest_path.parent_path() / name;
    auto sha = core::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    if (*sha != manifest.digests[i])
      return refuse(RefusalCode::ModelUnreadable, std::format("native RIFE: {} changed", manifest.pieces[i]));
    auto bytes = onnx::read_onnx_bytes(onnx);
    if (!bytes) return std::unexpected(std::move(bytes.error()));
    auto layers = onnx::rife_native_layers(*bytes);
    if (!layers) return std::unexpected(std::move(layers.error()));
    const int in = i == 0 ? 3 : kernels::rife_fused_block_channels(static_cast<int>(i) - 1);
    const int out = i == 0 ? kernels::kFusedEncodePlanes / 2 : kernels::kFusedOutChannels;
    if (auto ok = onnx::rife_native_check(*layers, in, out); !ok)
      return std::unexpected(std::move(ok.error()));
    pieces.push_back(native_piece(std::move(*layers)));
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
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused RIFE: fixed shape 1×11×{}×{} (the manifest's) expected, requested {}", h,
                              w, shape_text(shapes)));
  }
  if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "fused RIFE cancelled");
  return Artifact{.cache_key = std::format("{}{}", kRifeCudaArtifact, model.sha256), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> CudaBackend::load_rife_cuda(const Artifact& artifact) {
  auto manifest = onnx::load_rife_manifest(artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  auto pieces = native_pieces(artifact.path, *manifest);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  auto engine = RifeFusedEngine::load(rife_key(*manifest), *pieces, arena());
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info, std::format("direct CUDA RIFE: {}×{}, {} blocks", manifest->width,
                                         manifest->height, manifest->plan.blocks));
  return std::unique_ptr<Engine>(std::move(*engine));
}

// --- Queue ---

std::expected<void, Refusal> CudaBackend::enqueue_interpolation(InterpolationEngine& engine,
                                                                std::span<const Tensor> inputs,
                                                                std::span<Tensor> outputs) {
  // How the inputs were filled: the final warp of an image does not leave its window either.
  std::vector<rife::Filled> known;
  bool lost = false;
  for (const Tensor& input : inputs) {
    const auto found = std::ranges::find(rife_inputs_, input.handle + input.offset, &RifeInput::key);
    known.push_back(
        found != rife_inputs_.end()
            ? found->filled
            : rife::Filled{.window = {.x = 0, .y = 0, .width = width_of(input), .height = height_of(input)},
                           .frames = {}});
    lost |= known.back().window.width == 0;
  }
  // The chain reads the inputs and the frames left where they are, writes the outputs, the activation zone
  // and its own context.
  std::vector<Tensor> read(inputs.begin(), inputs.end());
  std::ranges::copy_if(engine.frames_read(inputs, known), std::back_inserter(read),
                       [](const Tensor& frame) { return frame.handle != 0; });
  const std::shared_ptr<SharedActivations>& zone = arena();
  std::expected<void, Refusal> ready = bind();
  if (ready && lost)
    ready =
        refuse(RefusalCode::SequenceOrder, std::format("{}: a frame of the input was freed", engine.name()));
  if (ready) ready = order_engine(&engine, read, outputs);
  // A refusal before the chain does not leave this call's announcement to the next one.
  if (!ready) {
    engine.drop_hint();
    return ready;
  }
  const Shape shape = engine.input_shape();
  GpuTiming& timing = stage_named("{} engine {}×{}", engine.name(), shape.dims[3], shape.dims[2]);
  role(Role::Interpolation).begin(stream_);
  timing.begin(stream_);
  auto queued = engine.enqueue(stream_, zone, inputs, outputs, known);
  timing.end(stream_);
  role(Role::Interpolation).end(stream_);
  if (std::string notice = engine.take_notice(); !notice.empty())
    log(BackendLogLevel::Warn,
        std::format("{} {}×{}: {}", engine.name(), shape.dims[3], shape.dims[2], notice));
  return queued;
}

}  // namespace kirari::gpu::cuda
