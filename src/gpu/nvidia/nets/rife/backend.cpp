// Sections : Entrée et mesures de RIFE ; RIFE fusionné.
//
// RIFE dans le backend CUDA : entrée remplie (rife_input, puis son
// instant seul par rife_time, les paires suivantes sans le maillage par rife_pair), recadrage de
// la sortie (rife_crop, du contrat) et mesures d'une paire (scores_start, scores_take).

#include "gpu/nvidia/backend.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cuda.h>
#include <format>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "core/utf8_path.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/rife/engine.h"
#include "gpu/nvidia/nets/rife/kernels.h"
#include "kernels/ref/half.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/rife.h"
#include "onnx/model_source.h"
#include "onnx/rife_native.h"
#include "onnx/rife_split.h"
#include "onnx/sha256.h"

// --- Entrée et mesures de RIFE ---

namespace kirari::gpu::cuda {
namespace {

bool fp16_planes(const Tensor& tensor, std::int64_t channels) {
  return tensor.type == TensorType::F16 && tensor.handle != 0 && tensor.shape.dims[0] == 1 &&
         tensor.shape.dims[1] == channels && tensor.shape.dims[2] > 0 && tensor.shape.dims[3] > 0;
}

int width_of(const Tensor& tensor) {
  return static_cast<int>(tensor.shape.dims[3]);
}
int height_of(const Tensor& tensor) {
  return static_cast<int>(tensor.shape.dims[2]);
}

void* address(const Tensor& tensor) {
  return reinterpret_cast<void*>(tensor.handle + tensor.offset);  // NOLINT(performance-no-int-to-ptr)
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
  // La fenêtre se lit sur le tenseur : le multiple de remplissage dépend du modèle (spec/rife.h).
  const kernels::RifeGeometry g =
      kernels::rife_window(width_of(a), height_of(a), width_of(input), height_of(input));
  if (!(t > 0.0F && t < 1.0F)) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("{} : instant {} hors de ]0, 1[", op, t));
  }
  if (auto ok = bind(); !ok) return ok;
  const RifeInputParams params{.a = address(a),
                               .b = address(b),
                               .width = g.width,
                               .height = g.height,
                               .padded_width = g.padded_width,
                               .padded_height = g.padded_height,
                               .left = g.left,
                               .top = g.top,
                               .black = 0.0F,  // la chaîne ingère en plage limitée : le noir vaut 0
                               .time = t,
                               .input = address(input),
                               .planes = static_cast<int>(planes),
                               .mesh = mesh};
  if (auto ok = order({a.handle, b.handle}, {input.handle}); !ok) return ok;
  // Le plan de l'instant est réécrit en entier : plus rien à reposer pour cette entrée.
  const std::uintptr_t key = input.handle + input.offset;
  std::erase_if(stale_times_, [key](const StaleTime& stale) { return stale.key == key; });
  // La fenêtre de l'image dans cette entrée, que le warp final de RIFE fusionné ne quitte pas (C03-03).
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
  // Seul le plan de l'instant change : les images et le maillage restent ceux de rife_input.
  // Une mise à valeur 16 bits du plan, sans noyau, au même arrondi que __float2half_rn.
  const std::size_t plane =
      static_cast<std::size_t>(width_of(input)) * static_cast<std::size_t>(height_of(input));
  const CUdeviceptr time_plane =
      input.handle + input.offset + std::size_t{kernels::kRifeChannelTime} * plane * sizeof(std::uint16_t);
  // RIFE fusionné ne lit que l'élément 0 du plan (étape 5.2) : un demi-flottant au lieu d'un plan entier.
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
  // Compact, le reste du plan garde l'instant d'avant : un moteur entier qui lirait cette entrée ensuite le
  // fera reposer (restore_rife_times, B03-04).
  const std::uintptr_t key = input.handle + input.offset;
  std::erase_if(stale_times_, [key](const StaleTime& stale) { return stale.key == key; });
  if (compact) {
    if (stale_times_.size() >= kStaleTimes) {
      // Le plus ancien n'est pas oublié avec son plan à moitié écrit : reposé tout de suite, sur cette voie,
      // pour un moteur entier qui lirait encore cette entrée.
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
  const RifeCropParams params{.padded = address(padded),
                              .padded_width = g.padded_width,
                              .padded_height = g.padded_height,
                              .left = g.left,
                              .top = g.top,
                              .width = g.width,
                              .height = g.height,
                              .out = address(out)};
  if (auto ok = order({padded.handle}, {out.handle}); !ok) return ok;
  GpuTiming& timing = stage("recadrage de RIFE");
  timing.begin(stream_);
  auto launched = cuda_check(launch_rife_crop(params, stream_), "rife_crop<<<>>>");
  timing.end(stream_);
  return launched;
}

std::expected<PairScores, Refusal> CudaBackend::scores_now(const Tensor& a, const Tensor& b) {
  // Son propre emplacement, hors de l'anneau des tickets : une mesure immédiate ne périme aucune mesure en
  // vol (les deux tickets de DistilDRBA après une image sautée, puis le contrôle des tuiles de SPAN).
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

// La place de l'écart des blocs, prise au premier besoin et reprise à une taille plus grande. Refusée, la
// mesure se fait sans : count nul, les tuiles de SPAN ne peuvent pas être reprises ; l'erreur est lue
// ici, sans quoi le cudaGetLastError du lancement suivant la prendrait pour la sienne. cudaFree et
// cudaFreeHost attendent l'appareil : une copie en vol sur l'ancienne place finit avant.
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
      return;  // ce qui a été pris est rendu à l'appel suivant
    }
    slot.blocks_room = count;
  }
  slot.blocks_count = count;
}

// La place des sommes de chaque bloc (KIRARI_AB_ORDERED_REDUCTIONS), comme reserve_blocks ; nulle si refusée.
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
  // Le flux ordonne les emplacements : un ticket périmé n'est plus relu, rien n'est à attendre.
  if (ready) ready = order({a.handle, b.handle}, {reinterpret_cast<std::uintptr_t>(slot.device)});
  if (ready)
    ready = cuda_check(cudaMemsetAsync(slot.device, 0, sizeof(PairSums), stream_), "cudaMemsetAsync");
  if (ready) {
    const PairDiffParams params{.a = address(a),
                                .b = address(b),
                                .width = width_of(a),
                                .height = height_of(a),
                                .levels = pair_levels_,  // la plage de la dernière source ingérée
                                .kr = pair_k_.kr,        // et sa matrice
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
  const kernels::RifeGeometry g = kernels::rife_geometry(width_of(a), height_of(a));
  slot.area = static_cast<double>(g.padded_width) * static_cast<double>(g.padded_height);
  slot.levels = pair_levels_;
  return {};
}

std::expected<PairScores, Refusal> CudaBackend::pair_read(const PairRead& slot) {
  // Attente hôte voulue : la décision de lancer RIFE dépend de cette paire (kernels/spec/detect.h).
  // Elle ne couvre que la mesure, pas ce que le flux a reçu depuis.
  if (auto ok = wait_event(slot.done); !ok) return std::unexpected(std::move(ok.error()));
  // Σ |ΔY| × (pas 8 bits / 255) sur l'aire remplie de RIFE, avec le pas de la mesure comme pour le pire bloc
  // (kernels::pair_scene_score, C50-01).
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

// --- RIFE fusionné ---

// RIFE fusionné dans le backend CUDA (kernels/spec/rife_fused.h) : « construire » un manifeste « .rifefused »
// rend un artefact sans rien construire ; « charger » relit les poids des morceaux qu'il nomme dans le réseau
// natif et fait un essai de toute la chaîne. Un refus ici fait passer la chaîne sur Vulkan (chain_setup.cpp)
// : l'ONNX d'origine n'est jamais touché.

namespace kirari::gpu::cuda {
namespace {

std::expected<onnx::RifeFusedManifest, Refusal> read_manifest(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (!file && !file.eof())
    return refuse(RefusalCode::FileUnreadable,
                  std::format("RIFE fusionné : {} illisible", core::to_utf8(path)));
  return onnx::parse_manifest(text);
}

RifeFusedKey rife_key(const onnx::RifeFusedManifest& manifest) {
  return {.height = manifest.height,
          .width = manifest.width,
          .motion = manifest.output == onnx::RifeFusedOutput::Motion,
          .warp = manifest.output == onnx::RifeFusedOutput::ImageCubic ? kernels::RifeWarp::CatmullRom
                                                                       : kernels::RifeWarp::Bilinear,
          .plan = manifest.plan};
}

// Les couches de l'encodeur et des blocs, lues dans les morceaux ONNX que nomme le manifeste (poids de 4.25
// lite déjà permutés), vérifiées par leur empreinte.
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
  auto manifest = read_manifest(model.onnx_path);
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
  auto manifest = read_manifest(artifact.path);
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
  // Un refus avant la chaîne ne laisse pas l'annonce de cet appel au suivant.
  if (auto ok = bind(); !ok) {
    engine.drop_hint();
    return ok;
  }
  // La chaîne lit l'entrée, écrit les sorties, la zone d'activation et son propre contexte.
  const std::shared_ptr<SharedActivations>& zone = arena();
  if (auto ok = order_engine(&engine, inputs, outputs, false); !ok) {
    engine.drop_hint();
    return ok;
  }
  const Shape shape = engine.input_shape();
  // Le warp final ne sort pas de l'image (C03-03) : sa fenêtre, connue de rife_input ; sinon le tenseur.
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
