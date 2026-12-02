// Sections : RIFE v1 sous TensorRT ; RIFE fusionné.
//
// RIFE dans le backend TensorRT de la tranche verticale : entrée remplie (rife_input, puis son
// instant seul par rife_time, les paires suivantes sans le maillage par rife_pair), recadrage de
// la sortie (rife_crop, du contrat) et mesures d'une paire (scores_start, scores_take).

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

#include "core/file_sync.h"
#include "core/utf8_path.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/rife/engine.h"
#include "gpu/nvidia/nets/rife/kernels.h"
#include "gpu/nvidia/tensorrt_backend.h"
#include "gpu/nvidia/verdict/fused_trial_refusal.h"
#include "kernels/ref/half.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/rife.h"
#include "prepare/derived_files.h"
#include "prepare/model_source.h"
#include "prepare/onnx_split.h"
#include "prepare/rife_native.h"
#include "prepare/rife_prewarm.h"
#include "prepare/rife_split.h"
#include "prepare/sha256.h"

// --- RIFE v1 sous TensorRT ---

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

std::expected<void, Refusal> TensorRtBackend::rife_input(const Tensor& a, const Tensor& b, float t,
                                                         const Tensor& input) {
  return fill_rife(a, b, t, input, true, "rife_input");
}

std::expected<void, Refusal> TensorRtBackend::rife_pair(const Tensor& a, const Tensor& b, float t,
                                                        const Tensor& input) {
  return fill_rife(a, b, t, input, false, "rife_pair");
}

std::expected<void, Refusal> TensorRtBackend::fill_rife(const Tensor& a, const Tensor& b, float t,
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

void TensorRtBackend::note_rife_reader(const Tensor& input, bool compact) {
  const std::uintptr_t key = input.handle + input.offset;
  const auto found = std::ranges::find(compact_rife_inputs_, key);
  if (compact && found == compact_rife_inputs_.end()) {
    if (compact_rife_inputs_.size() >= 8) compact_rife_inputs_.erase(compact_rife_inputs_.begin());
    compact_rife_inputs_.push_back(key);
  } else if (!compact && found != compact_rife_inputs_.end()) {
    compact_rife_inputs_.erase(found);
  }
}

void TensorRtBackend::forget_rife_input(std::uintptr_t key) {
  std::erase(compact_rife_inputs_, key);
  std::erase_if(rife_windows_, [key](const RifeWindow& known) { return known.key == key; });
  std::erase_if(stale_times_, [key](const StaleTime& stale) { return stale.key == key; });
}

std::expected<void, Refusal> TensorRtBackend::restore_rife_times(std::span<const Tensor> inputs) {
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

std::expected<void, Refusal> TensorRtBackend::rife_time(const Tensor& input, float t) {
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

std::expected<void, Refusal> TensorRtBackend::rife_crop(const Tensor& padded, const Tensor& out) {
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

std::expected<PairScores, Refusal> TensorRtBackend::scores_now(const Tensor& a, const Tensor& b) {
  // Son propre emplacement, hors de l'anneau des tickets : une mesure immédiate ne périme aucune mesure en
  // vol (les deux tickets de DistilDRBA après une image sautée, puis le contrôle des tuiles de SPAN).
  PairRead& slot = pair_reads_[kPendingReadbacks];
  if (auto ok = pair_launch(slot, a, b); !ok) return std::unexpected(std::move(ok.error()));
  return pair_read(slot);
}

std::expected<std::uint64_t, Refusal> TensorRtBackend::scores_start(const Tensor& a, const Tensor& b) {
  const std::uint64_t ticket = pair_tickets_ + 1;
  PairRead& slot = pair_reads_[ticket % kPendingReadbacks];
  if (auto ok = pair_launch(slot, a, b); !ok) return std::unexpected(std::move(ok.error()));
  pair_tickets_ = ticket;
  slot.ticket = ticket;
  return ticket;
}

std::expected<PairScores, Refusal> TensorRtBackend::scores_take(std::uint64_t ticket) {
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
void TensorRtBackend::reserve_blocks(PairRead& slot, std::size_t count) {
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

std::expected<void, Refusal> TensorRtBackend::pair_launch(PairRead& slot, const Tensor& a, const Tensor& b) {
  if (!fp16_planes(a, 3) || !fp16_planes(b, 3) || a.shape.dims != b.shape.dims) {
    return refuse(RefusalCode::ShapeInvalid, "scores_start : deux images RGB FP16 de même taille attendues");
  }
  std::expected<void, Refusal> ready = bind();
  if (ready) ready = reserve_readback(slot, sizeof(PairSums));
  const auto blocks_of = [](int side) {
    return static_cast<std::uint32_t>((side + kernels::kHeldBlock - 1) / kernels::kHeldBlock);
  };
  slot.blocks_x = blocks_of(width_of(a));
  if (ready) reserve_blocks(slot, std::size_t{slot.blocks_x} * blocks_of(height_of(a)));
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
                                .blocks = slot.blocks_count > 0 ? slot.blocks_device : nullptr};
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

std::expected<PairScores, Refusal> TensorRtBackend::pair_read(const PairRead& slot) {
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

// RIFE fusionné dans le backend TensorRT (kernels/spec/rife_fused.h) : « construire » un manifeste «
// .rifefused » lance trtexec sur chacun des six morceaux qu'il nomme ; « charger » les charge ensemble et
// fait un essai de toute la chaîne. Tout refus ici fait reprendre la chaîne sur le moteur RIFE entier
// (chain_setup.cpp) : l'ONNX d'origine n'est jamais touché.

namespace kirari::gpu::cuda {
namespace {

// Le seuil de l'essai du RIFE natif contre TensorRT FP16 (docs/rife-natif.md) ; la séance finale vise 50 dB.
constexpr double kNativeMinDb = 45.0;

std::expected<prepare::RifeFusedManifest, Refusal> read_manifest(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (!file && !file.eof())
    return refuse(RefusalCode::FileUnreadable,
                  std::format("RIFE fusionné : {} illisible", core::to_utf8(path)));
  return prepare::parse_manifest(text);
}

RifeFusedKey rife_key(const prepare::RifeFusedManifest& manifest) {
  return {.height = manifest.height,
          .width = manifest.width,
          .motion = manifest.output == prepare::RifeFusedOutput::Motion,
          .warp = manifest.output == prepare::RifeFusedOutput::ImageCubic ? kernels::RifeWarp::CatmullRom
                                                                          : kernels::RifeWarp::Bilinear,
          .plan = manifest.plan};
}

// Les couches de l'encodeur et des blocs, lues dans les morceaux ONNX que nomme le manifeste (le même
// découpage que les moteurs TensorRT, poids de 4.25 lite déjà permutés), vérifiées par leur empreinte.
std::expected<std::vector<RifeNativePiece>, Refusal> native_pieces(
    const std::filesystem::path& manifest_path, const prepare::RifeFusedManifest& manifest) {
  std::vector<RifeNativePiece> pieces;
  for (std::size_t i = 0; i < manifest.pieces.size(); ++i) {
    const std::filesystem::path onnx = manifest_path.parent_path() / core::path_from_utf8(manifest.pieces[i]);
    if (i < manifest.digests.size()) {
      auto sha = prepare::sha256_file_known(onnx);
      if (!sha) return std::unexpected(std::move(sha.error()));
      if (*sha != manifest.digests[i])
        return refuse(RefusalCode::ModelUnreadable,
                      std::format("RIFE natif : {} a changé", manifest.pieces[i]));
    }
    auto bytes = prepare::read_onnx_bytes(onnx);
    if (!bytes) return std::unexpected(std::move(bytes.error()));
    auto layers = prepare::rife_native_layers(*bytes);
    if (!layers) return std::unexpected(std::move(layers.error()));
    const int in = i == 0 ? 3 : kernels::rife_fused_block_channels(static_cast<int>(i) - 1);
    const int out = i == 0 ? kernels::kFusedEncodePlanes / 2 : kernels::kFusedOutChannels;
    if (auto ok = prepare::rife_native_check(*layers, in, out); !ok)
      return std::unexpected(std::move(ok.error()));
    RifeNativePiece& piece = pieces.emplace_back();
    for (prepare::RifeNativeLayer& layer : *layers) {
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

// Le préfixe de l'encodeur Lite livré, coupé juste avant sa transposée.
std::expected<ModelSpec, Refusal> lite_encoder_body(const std::filesystem::path& source, int h, int w) {
  auto bytes = prepare::read_onnx_bytes(source);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  const prepare::SplitTensor in{.name = "/Reshape_output_0", .dims = {1, 3, h, w}};
  const prepare::SplitTensor out{.name = "/encode/relu_2/LeakyRelu_output_0", .dims = {1, 16, h / 2, w / 2}};
  auto cut = prepare::extract_subgraph(*bytes, std::span(&in, 1), std::span(&out, 1), "encode-body");
  if (!cut) return std::unexpected(std::move(cut.error()));
  const auto digest = prepare::sha256_hex(prepare::byte_text(*cut));
  const auto onnx =
      source.parent_path() / core::path_from_utf8(std::format("{}-body-{}.onnx", core::to_utf8(source.stem()),
                                                              digest.substr(0, 16)));
  if (!prepare::file_matches(onnx, cut->size(), digest)) {
    if (auto stored = core::write_atomic(onnx, *cut); !stored)
      return std::unexpected(std::move(stored.error()));
  }
  return ModelSpec{.id = core::to_utf8(onnx.stem()),
                   .onnx_path = onnx,
                   .sha256 = digest,
                   .precision = TensorType::F16,
                   .tuned = false};
}

bool supports_lite_encoder_body(const cudaDeviceProp& device, const RifeFusedKey& key,
                                const std::filesystem::path& manifest) {
  // L'empreinte du Lite livré fait partie du nom dérivé (prepare/rife_split.cpp).
  return device.major == 8 && device.minor == 9 && key.motion && key.height == 1088 && key.width == 1920 &&
         core::to_utf8(manifest.stem()).ends_with("-8b30b93ef8ab0b3c-motion");
}

template <class MakeCheck>
std::expected<std::string, Refusal> build_lite_encoder_body(const std::filesystem::path& source,
                                                            const RifeFusedKey& key,
                                                            prepare::TrtexecConfig config,
                                                            const MakeCheck& make_check, Progress& progress) {
  auto body = lite_encoder_body(source, key.height, key.width);
  if (!body) return std::unexpected(std::move(body.error()));
  config.hwc8_output = true;
  config.prewarm_cache = prepare::rife_encoder_needs_prewarm(*body, config);
  const auto contract = rife_encoder_body_contract(key);
  const auto check = make_check(*body, config.input_name, contract);
  const prepare::TrtexecBuilder builder(std::move(config), check, check);
  const Shape& in = contract.input;
  const auto count = static_cast<float>(key.engines.size());
  Progress part{.report =
                    [&progress, count](float fraction, const std::string& stage) {
                      if (progress.report)
                        progress.report((count + fraction) / (count + 1.0F),
                                        "RIFE Lite : encodeur hybride : " + stage);
                    },
                .stop = progress.stop};
  auto built = builder.build(*body, ShapeSet{.min = in, .opt = in, .max = in}, part);
  if (!built) return std::unexpected(std::move(built.error()));
  return core::to_utf8(built->path.filename());
}

// L'identité d'un verdict gardé (rife_native_verdict.h) : la carte (nom, architecture, UUID), le pilote, les
// moteurs de la chaîne (clé d'artefact : taille, variante, warp, plan, noms des moteurs), les sources des
// noyaux natifs et le seuil. Un changement de l'un refait l'essai.
std::string verdict_identity(const cudaDeviceProp& device, int driver, const std::string& artifact_key) {
  std::string uuid;
  for (const char byte : device.uuid.bytes) uuid += std::format("{:02x}", static_cast<std::uint8_t>(byte));
  return std::format("{}|sm{}.{}|{}|CUDA {}|{}|{}|{:.1f}", device.name, device.major, device.minor, uuid,
                     driver, artifact_key, KIRARI_RIFE_NATIVE_SOURCES, kNativeMinDb);
}

}  // namespace

std::expected<Artifact, Refusal> TensorRtBackend::build_rife_fused(const ModelSpec& model,
                                                                   const ShapeSet& shapes,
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
  if (rife_cuda_direct_) {
    return Artifact{.cache_key = std::format("{}{}", kRifeCudaArtifact, model.sha256),
                    .path = model.onnx_path};
  }
  // Un plan importé ou construit doit présenter exactement le contrat du consommateur, pas seulement se
  // charger.
  const auto make_check = [this](ModelSpec piece, std::string input_name, RifePieceContract contract) {
    return make_single_piece_check(
        std::move(piece), std::move(input_name), "RIFE",
        [contract](const TrtEngine& engine) { return rife_piece_matches(engine, contract); });
  };
  const auto config = trtexec_config();
  // Les blocs, sous --rife-hwc8, en E/S HWC8 (kTrialRifeHwc8) ; l'encodeur reste en plans : sa sortie est
  // relue par plans par les noyaux de colle, et ses copies ne pèsent que 2 % de la passe.
  auto block_config = config;
  block_config.hwc8_io = rife_hwc8_ || rife_native_;  // le natif lit et écrit X et Y en HWC8
  const std::filesystem::path folder = model.onnx_path.parent_path();
  const std::size_t count = manifest->pieces.size();
  RifeFusedKey key = rife_key(*manifest);
  const bool try_body = rife_native_ && supports_lite_encoder_body(properties_, key, model.onnx_path);
  const auto total = count + (try_body ? 1U : 0U);
  for (std::size_t i = 0; i < count; ++i) {
    const std::filesystem::path onnx =
        folder / core::path_from_utf8(manifest->pieces[i]);  // noms en UTF-8 (A04-04)
    auto sha = prepare::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    const ModelSpec piece{
        .id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha, .precision = TensorType::F16};
    auto piece_config = i == 0 ? config : block_config;
    if (i == 0) piece_config.prewarm_cache = prepare::rife_encoder_needs_prewarm(piece, piece_config);
    const auto contract = rife_piece_contract(key, i, piece_config.hwc8_io);
    const auto check = make_check(piece, piece_config.input_name, contract);
    const prepare::TrtexecBuilder builder(piece_config, check, check);
    const Shape& input = contract.input;
    // La progression de la chaîne : le morceau i occupe le i-ième sixième.
    Progress part{.report =
                      [&progress, i, total](float fraction, const std::string& stage) {
                        if (!progress.report) return;
                        progress.report((static_cast<float>(i) + fraction) / static_cast<float>(total),
                                        std::format("RIFE fusionné {}/{} : {}", i + 1, total, stage));
                      },
                  .stop = progress.stop};
    auto built = builder.build(piece, ShapeSet{.min = input, .opt = input, .max = input}, part);
    if (!built) return std::unexpected(std::move(built.error()));
    key.engines.push_back(core::to_utf8(built->path.filename()));
  }
  if (try_body) {
    auto body = build_lite_encoder_body(folder / core::path_from_utf8(manifest->pieces.front()), key, config,
                                        make_check, progress);
    if (body)
      key.encode_body = std::move(*body);
    else if (fused_trial::fatal(body.error().code))
      return std::unexpected(std::move(body.error()));
    else
      log(BackendLogLevel::Warn, "RIFE Lite : préfixe hybride écarté : " + body.error().detail);
  }
  return Artifact{.cache_key = rife_fused_artifact_key(key), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> TensorRtBackend::load_rife_cuda(const Artifact& artifact) {
  auto manifest = read_manifest(artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  auto pieces = native_pieces(artifact.path, *manifest);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  auto engine = RifeFusedEngine::load_native(rife_key(*manifest), *pieces, arena());
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info, std::format("RIFE CUDA direct : {}×{}, {} blocs", manifest->width,
                                         manifest->height, manifest->plan.blocks));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<std::unique_ptr<Engine>, Refusal> TensorRtBackend::load_rife_fused(const Artifact& artifact) {
  const std::optional<RifeFusedKey> key = rife_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "RIFE fusionné : clé d'artefact illisible");
  auto engine = RifeFusedEngine::load(*runtime_, cache_dir_, *key, arena());
  if (!engine) return std::unexpected(std::move(engine.error()));
  if (rife_native_) {
    // Un refus laisse la chaîne à TensorRT, chargée et intacte, sauf un contexte perdu : un noyau fautif
    // pendant l'essai (accès hors limites) le perd, TensorRT n'y peut plus rien non plus, le chargement
    // échoue au lieu de rendre une chaîne morte.
    auto kept = settle_rife_native(**engine, artifact);
    if (!kept && fused_trial::fatal(kept.error().code)) return std::unexpected(std::move(kept.error()));
    if (!kept)
      log(BackendLogLevel::Warn, "RIFE natif refusé, TensorRT garde la chaîne : " + kept.error().detail);
  }
  log(BackendLogLevel::Info,
      std::format(
          "RIFE fusionné chargé : {}×{}, {} blocs, sortie {}", key->width, key->height, key->plan.blocks,
          key->motion ? "flot et masque"
                      : (key->warp == kernels::RifeWarp::CatmullRom ? "image (warp Catmull-Rom)" : "image")));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<void, Refusal> TensorRtBackend::settle_rife_native(RifeFusedEngine& engine,
                                                                 const Artifact& artifact) {
  auto manifest = read_manifest(artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  auto pieces = native_pieces(artifact.path, *manifest);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  const auto finish = [&]() -> std::expected<void, Refusal> {
    if (!engine.can_try_hybrid_encoder()) return {};
    auto hybrid = engine.try_hybrid_encoder(pieces->front().back(), arena());
    if (!hybrid && fused_trial::fatal(hybrid.error().code)) return std::unexpected(std::move(hybrid.error()));
    if (hybrid)
      log(BackendLogLevel::Info, *hybrid);
    else
      log(BackendLogLevel::Info, "RIFE Lite : encodeur complet conservé (" + hybrid.error().detail + ")");
    return {};
  };
  const std::filesystem::path file = cache_dir_ / rife_verdict::file_name(verdict_identity(
                                                      properties_, driver_version_, artifact.cache_key));
  std::ifstream in(file, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  if (const auto verdict = rife_verdict::parse(text, pieces->size(), rife_verdict::kOptionsMax)) {
    auto cached = engine.try_cached(*pieces, arena(), *verdict);
    if (!cached) return std::unexpected(std::move(cached.error()));
    for (const std::string& line : cached->lines)
      log(cached->held ? BackendLogLevel::Info : BackendLogLevel::Warn, line);
    if (cached->held) return finish();
  }
  // Ada et RTX 50 : le mélange fixé de l'architecture, sans chrono ; gardé ensuite comme verdict.
  if (const auto fixed = engine.fixed_verdict(properties_.major, properties_.minor, kNativeMinDb)) {
    auto tried = engine.try_cached(*pieces, arena(), *fixed);
    if (!tried) return std::unexpected(std::move(tried.error()));
    for (const std::string& line : tried->lines)
      log(tried->held ? BackendLogLevel::Info : BackendLogLevel::Warn, line);
    if (tried->held) {
      if (auto saved = core::write_text_atomically(file, rife_verdict::text_of(tried->verdict)); !saved)
        log(BackendLogLevel::Warn, "RIFE natif : verdict non gardé : " + saved.error().detail);
      return finish();
    }
  }
  auto trial = engine.try_native(*pieces, arena(), kNativeMinDb);
  if (!trial) return std::unexpected(std::move(trial.error()));
  // Les temps et la justesse de chaque morceau, le profil des couches, puis le verdict.
  for (std::size_t i = 0; i < trial->lines.size(); ++i)
    log(i + 1 == trial->lines.size() && !engine.native() ? BackendLogLevel::Warn : BackendLogLevel::Info,
        trial->lines[i]);
  if (auto saved = core::write_text_atomically(file, rife_verdict::text_of(trial->verdict)); !saved)
    log(BackendLogLevel::Warn, "RIFE natif : verdict non gardé, l'essai se refera : " + saved.error().detail);
  return finish();
}

std::expected<void, Refusal> TensorRtBackend::enqueue_rife_fused(RifeFusedEngine& engine,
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
