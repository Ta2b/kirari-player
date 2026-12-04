// Sections : Paquet .span8 ; Dérivation native.
//
// Le SPAN entier en FP8 dans le backend TensorRT : « construire » un paquet « .span8 » ne lance pas trtexec,
// cela vérifie le paquet et la taille ; « charger » envoie les poids et essaie les noyaux. Tout refus ici
// fait reprendre la chaîne sur TensorRT FP16 (chain_setup.cpp) : le SPAN d'origine n'est jamais touché.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <format>
#include <optional>
#include <span>
#include <vector>

#include "gpu/nvidia/io/ring_slot.h"
#include "gpu/nvidia/nets/span/engine.h"
#include "gpu/nvidia/nets/span/net.h"
#include "gpu/nvidia/nets/span/ref.h"
#include "gpu/nvidia/sched/span_timing.h"
#include "gpu/nvidia/tensorrt_backend.h"
#include "gpu/nvidia/trt/engine.h"
#include "gpu/span_fp8/derive.h"
#include "gpu/span_fp8/metrics.h"
#include "gpu/span_fp8/package.h"

// --- Paquet .span8 ---

namespace kirari::gpu::cuda {
namespace {

// Le FP8 sur Ada seulement ; le FP16 natif aussi sur RTX 20, 30 et 50 (SpanFp8Net::supported_fp16_device).
std::expected<void, Refusal> device_refusal(const cudaDeviceProp& properties, bool fp16) {
  const bool supported = fp16 ? SpanFp8Net::supported_fp16_device(properties.major, properties.minor)
                              : SpanFp8Net::supported_device(properties.major, properties.minor);
  if (supported) return {};
  return refuse(
      RefusalCode::FormatUnsupported,
      std::format("SPAN {} (CUTLASS) : {} (sm {}.{}) n'est pas pris, ou backend construit sans CUTLASS",
                  fp16 ? "FP16 natif" : "FP8", properties.name, properties.major, properties.minor));
}

}  // namespace

std::expected<Artifact, Refusal> TensorRtBackend::build_span_fp8(const ModelSpec& model,
                                                                 const ShapeSet& shapes) {
  if (!SpanFp8Net::supported_device(properties_.major, properties_.minor) &&
      !SpanFp8Net::supported_fp16_device(properties_.major, properties_.minor))
    return std::unexpected(device_refusal(properties_, false).error());
  const Shape& shape = shapes.opt;
  if (!(shapes.min == shape) || !(shapes.max == shape) || shape.dims[0] != 1 || shape.dims[1] != 3) {
    return refuse(RefusalCode::ShapeInvalid, "SPAN FP8 : une forme fixe 1×3×H×W est attendue");
  }
  const std::int64_t height = shape.dims[2], width = shape.dims[3];
  // Un seul plafond, celui de size_refusal (B02-04) ; borné avant le rétrécissement en int.
  if (height <= 0 || width <= 0 || height > span_fp8::kMaxSide || width > span_fp8::kMaxSide)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("SPAN FP8 : taille {}x{} hors de 1 à {}", width, height, span_fp8::kMaxSide));
  if (const std::string why = span_fp8::size_refusal(static_cast<int>(height), static_cast<int>(width));
      !why.empty())
    return refuse(RefusalCode::FormatUnsupported, "SPAN FP8 : " + why);
  auto bytes = read_span_fp8_package(model.onnx_path);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  auto parsed = span_fp8::parse(*bytes);  // un paquet abîmé se refuse ici, avant tout envoi sur l'appareil
  if (!parsed) return std::unexpected(std::move(parsed.error()));
  if (auto ok = device_refusal(properties_, parsed->fp16); !ok) return std::unexpected(std::move(ok.error()));
  return Artifact{.cache_key = span_fp8_artifact_key(span_fp8::crc32(*bytes), static_cast<int>(height),
                                                     static_cast<int>(width)),
                  .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> TensorRtBackend::load_span_fp8(const Artifact& artifact) {
  const std::optional<Shape> shape = span_fp8_artifact_shape(artifact.cache_key);
  const std::optional<std::uint32_t> crc = span_fp8_artifact_crc(artifact.cache_key);
  if (!shape || !crc) return refuse(RefusalCode::GraphInvalid, "SPAN FP8 : clé d'artefact illisible");
  const bool native_blocks =
      span_fp8_native_blocks_ && SpanFp8Net::supported_device(properties_.major, properties_.minor);
  const bool vertical_winograd = properties_.major == 8 && properties_.minor == 9;
  auto engine = SpanFp8Engine::load(artifact.path, *crc, static_cast<int>(shape->dims[2]),
                                    static_cast<int>(shape->dims[3]), arena(), span_native_, native_blocks,
                                    vertical_winograd, sharp1_winograd_);
  if (!engine) return std::unexpected(std::move(engine.error()));
  if ((*engine)->fp16())
    log(BackendLogLevel::Info,
        std::format("SPAN FP16 natif chargé : {}×{}, sommes {}", shape->dims[3], shape->dims[2],
                    (*engine)->sums() == SpanNativeSums::F32 ? "f32" : "f16"));
  else
    log(BackendLogLevel::Info,
        std::format("SPAN FP8 ({}) chargé : {}×{}{}",
                    (*engine)->native_blocks() ? "ReLU natives" : "noyaux CUTLASS", shape->dims[3],
                    shape->dims[2], (*engine)->native_edges() ? ", bords natifs" : ""));
  if (const auto notice = (*engine)->native_blocks_notice(); !notice.empty())
    log(BackendLogLevel::Info, notice);
  if (const auto notice = (*engine)->winograd_notice(); !notice.empty()) log(BackendLogLevel::Info, notice);
  if (span_fp8_native_blocks_ && !native_blocks)
    log(BackendLogLevel::Info, "SPAN FP8 : option des ReLU natives disponible sur Ada");
  if (const std::optional<double> db = (*engine)->native_check_db())
    log(BackendLogLevel::Info,
        std::format(
            "SPAN FP16 natif ({}) : sortie de la carte à {:.1f} dB du calcul du processeur, au chargement",
            properties_.name, *db));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<void, Refusal> TensorRtBackend::enqueue_ring(Engine& engine, std::span<const Tensor> inputs,
                                                           std::span<Tensor> outputs,
                                                           const RingTarget& target) {
  auto* fused = dynamic_cast<SpanFp8Engine*>(&engine);
  // L'appelant peut omettre le tenseur s'il ne consomme que la surface FP16 native.
  if (outputs.empty()) {
    if (fused == nullptr || !fused->fp16() || target.slot == nullptr ||
        fused->output_shape().dims[2] != target.slot->height ||
        fused->output_shape().dims[3] != target.slot->width)
      return refuse(RefusalCode::FormatUnsupported, "SPAN : écriture d'anneau sans cache indisponible");
    return enqueue_span_fp8(*fused, inputs, outputs, &target);
  }
  // La sortie doit avoir la taille de l'emplacement (write_ring le refuserait sinon) : le chemin commun dit
  // alors pourquoi.
  const bool direct = fused != nullptr && target.slot != nullptr && outputs.size() == 1 &&
                      outputs[0].type == TensorType::F16 && outputs[0].shape.dims[2] == target.slot->height &&
                      outputs[0].shape.dims[3] == target.slot->width;
  if (!direct) return Backend::enqueue_ring(engine, inputs, outputs, target);
  return enqueue_span_fp8(*fused, inputs, outputs, &target);
}

std::expected<void, Refusal> TensorRtBackend::enqueue_span_fp8(SpanFp8Engine& engine,
                                                               std::span<const Tensor> inputs,
                                                               std::span<Tensor> outputs,
                                                               const RingTarget* ring) {
  if (auto ok = bind_joined(ring); !ok) return ok;
  // Les noyaux lisent l'entrée, écrivent la sortie et leur zone d'activation ; par tuiles, ils lisent aussi
  // la sortie d'avant pour la décaler ou la copier (nets/span/engine.cpp).
  const std::shared_ptr<SharedActivations>& zone = arena();
  std::array<Tensor, 2> reads{};
  std::span<const Tensor> ordered = inputs;
  if (const Tensor* previous = engine.tile_read(); previous != nullptr && inputs.size() == 1) {
    reads = {inputs[0], *previous};
    ordered = reads;
  }
  if (auto ok = order_engine(&engine, ordered, outputs, false); !ok) return ok;
  const Shape shape = engine.input_shape();
  const char* precision = engine.fp16()            ? "SPAN FP16 natif"
                          : engine.native_blocks() ? "FP8 ReLU natives"
                                                   : "FP8";
  GpuTiming& timing =
      stage_named("moteur {} {}×{}×{}", precision, shape.dims[1], shape.dims[2], shape.dims[3]);
  role(Role::Upscale).begin(stream_);
  timing.begin(stream_);
  // Les trois parts au profil de fin (span_parts_) : le temps du rôle en lecture, plus long qu'au banc, dit
  // ainsi s'il vient des noyaux eux-mêmes (corps) ou de l'anneau que l'affichage tient (attente).
  span_part(SpanPart::Body).begin(stream_);
  ImportedSlot* imported = nullptr;
  auto queued = engine.enqueue_body(stream_, zone, inputs, outputs, ring != nullptr)
                    .and_then([&]() -> std::expected<void, Refusal> {
                      span_part(SpanPart::Body).end(stream_);
                      if (ring != nullptr) {
                        // L'attente de l'emplacement vient après le corps : SPAN n'est pas retenu derrière un
                        // emplacement que l'affichage tient encore, seule la queue l'est.
                        span_part(SpanPart::SlotWait).begin(stream_);
                        auto begun = begin_slot(*ring->slot, ring->sync);
                        span_part(SpanPart::SlotWait).end(stream_);
                        if (!begun) return std::unexpected(std::move(begun.error()));
                        imported = *begun;
                      }
                      const SpanFp8Ring surface = imported == nullptr
                                                      ? SpanFp8Ring{}
                                                      : SpanFp8Ring{.surface = imported->surface(),
                                                                    .width = ring->slot->width,
                                                                    .height = ring->slot->height};
                      span_part(SpanPart::Tail).begin(stream_);
                      auto tail = engine.enqueue_tail(stream_, outputs, surface);
                      span_part(SpanPart::Tail).end(stream_);
                      return tail;
                    });
  timing.end(stream_);
  role(Role::Upscale).end(stream_);
  if (!inputs.empty()) chain_span_->finish(inputs[0].handle, stream_);
  if (std::string notice = engine.take_notice(); !notice.empty())
    log(BackendLogLevel::Warn, std::format("{} {}×{} : {}", precision, shape.dims[3], shape.dims[2], notice));
  if (!queued || imported == nullptr) return queued;
  return finish_slot(*imported, ring->sync);
}

}  // namespace kirari::gpu::cuda

// --- Dérivation native ---

// La dérivation native du paquet « .span8 » dans le backend TensorRT (Backend::derive_span_fp8,
// docs/moteurs.md) : ce que tools/span/derive_span_fp8.py fait avec ONNX Runtime, mais par les
// noyaux CUTLASS mêmes du lecteur.
//
//   1. La référence FP16 (nets/span/ref.h) passe les images de calibration et relève le maximum de |valeur|
//      des tenseurs que le réseau FP8 quantifie ; échelle = maximum × 1,25 / 448 (gpu/span_fp8/derive.h :
//      scales_from_peaks, marge de tête B02-02), comme l'outil Python.
//   2. Le réseau FP8 (nets/span/net.h), à ces échelles, passe les images de validation, mises de côté ; sa
//      sortie est jugée contre celle de la même référence FP16 (PSNR, SSIM de gpu/span_fp8/metrics.h).
//      Les maxima des tenseurs se relèvent aussi sur elles : un tenseur au-delà de 448 × son échelle y serait
//      écrêté, et la porte refuse (span_fp8::judge_peaks, C02-04).
//   3. Le temps du réseau FP8, à la taille de travail de la lecture (C02-05), contre celui du SPAN FP16 de
//      TensorRT que la requête apporte : mesurés ensemble, sur le même flux, par tours intercalés
//      (span_timing.h, C02-01). Le lecteur exige le gain (B02-01).
//   La variante à accumulateur f16 hors blocs (conv_cat et to_pixel, étape 3.5a) passe les mêmes images et la
//   même mesure ; l'application la garde si sa porte passe, que le PSNR moyen perd ≤ 0,3 dB et qu'elle va
//   plus vite (C02-03).
//
// La référence est le SPAN en FP16 par les convolutions CUTLASS, pas le moteur TensorRT : construire un
// moteur TensorRT pour la dériver coûterait une minute, et ses échelles seraient relevées sur un graphe fondu
// dont les tenseurs intermédiaires ne sont plus ceux des noyaux. La comparaison au FP16 de TensorRT se fait
// par le test caché [.span_derive] (tests/unit/backend_tensorrt/span_derive_test.cpp) et l'outil
// kirari_span_fp8_run.

namespace kirari::gpu::cuda {
namespace {

// Mémoire d'appareil et flux rendus quoi qu'il arrive.
struct Scratch {
  void* input = nullptr;
  void* output_ref = nullptr;
  void* output_fp8 = nullptr;
  void* output_trt = nullptr;  // la sortie du SPAN FP16 de TensorRT chronométré
  void* workspace = nullptr;
  cudaStream_t stream = nullptr;
  Scratch() = default;
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;
  ~Scratch() {
    if (stream != nullptr) cudaStreamDestroy(stream);
    release();
  }
  void release() {
    for (void** p : {&input, &output_ref, &output_fp8, &output_trt, &workspace}) {
      if (*p != nullptr) cudaFree(*p);
      *p = nullptr;
    }
  }
};

std::unexpected<Refusal> cuda_refusal(cudaError_t error, const char* step) {
  static_cast<void>(cudaGetLastError());
  return refuse(
      error == cudaErrorMemoryAllocation ? RefusalCode::GpuMemoryExhausted : RefusalCode::VendorCallFailed,
      std::format("dérivation du SPAN FP8 ({}) : {}", step, cudaGetErrorString(error)));
}

// Une image 8 bits planaire, en FP16 NCHW (valeurs de 0 à 1).
std::vector<__half> to_half(const SpanStill& still) {
  std::vector<__half> out(still.rgb.size());
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] = __float2half(static_cast<float>(still.rgb[i]) / 255.0F);
  return out;
}

// La sortie FP16 d'un passage, rapportée à [0, 1].
std::vector<float> to_unit(const std::vector<__half>& half) {
  std::vector<float> out(half.size());
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = std::clamp(__half2float(half[i]), 0.0F, 1.0F);
  return out;
}

// Les réseaux FP8 (et f16 si with_f16) refaits à la taille de la mesure, avec leurs tampons ; l'entrée
// remplie d'une valeur quelconque mais finie (0,53 partout) : le temps des noyaux ne dépend pas des valeurs.
std::expected<void, Refusal> resize_nets(SpanFp8Weights& weights, bool acc16, bool with_f16, int width,
                                         int height, Scratch& scratch, std::unique_ptr<SpanFp8Net>& net,
                                         std::unique_ptr<SpanFp8Net>& net16) {
  net16.reset();
  net.reset();
  scratch.release();
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string why;
  weights.acc16 = acc16;
  net = SpanFp8Net::create(weights, height, width, status, why);
  if (!net)
    return refuse(status == SpanFp8Status::OutOfMemory ? RefusalCode::GpuMemoryExhausted
                                                       : RefusalCode::VendorCallFailed,
                  "temps du SPAN FP8 : " + why);
  weights.acc16 = true;
  if (with_f16) net16 = SpanFp8Net::create(weights, height, width, status, why);
  const std::size_t in_bytes =
      3 * static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * sizeof(__half);
  for (void** buffer : {&scratch.input, &scratch.output_fp8})
    if (auto e = cudaMalloc(buffer, buffer == &scratch.input ? in_bytes : in_bytes * 4); e != cudaSuccess)
      return cuda_refusal(e, "cudaMalloc");
  if (auto e = cudaMalloc(&scratch.workspace, static_cast<std::size_t>(net->workspace_bytes()));
      e != cudaSuccess)
    return cuda_refusal(e, "cudaMalloc");
  net->bind(scratch.workspace);
  if (net16) net16->bind(scratch.workspace);
  if (auto e = cudaMemsetAsync(scratch.input, 0x38, in_bytes, scratch.stream); e != cudaSuccess)
    return cuda_refusal(e, "cudaMemset");
  return {};
}

// Le moteur SPAN FP16 de TensorRT lu, sa forme vérifiée (une entrée width × height, une sortie), et la sortie
// ×2 allouée dans scratch.output_trt.
std::expected<std::unique_ptr<TrtEngine>, Refusal> load_fp16(nvinfer1::IRuntime& runtime,
                                                             const std::filesystem::path& path, int width,
                                                             int height, Scratch& scratch) {
  auto loaded = TrtEngine::load(runtime, path);
  if (!loaded) return std::unexpected(std::move(loaded.error()));
  std::unique_ptr<TrtEngine> trt = std::move(*loaded);
  const Shape expected{.dims = {1, 3, height, width}};
  if (trt->input_names().size() != 1 || trt->output_names().size() != 1 || !(trt->input_shape(0) == expected))
    return refuse(
        RefusalCode::ShapeInvalid,
        std::format("temps du SPAN FP16 : moteur de forme {}, {}x{} attendu",
                    shape_text(ShapeSet{
                        .min = trt->input_shape(0), .opt = trt->input_shape(0), .max = trt->input_shape(0)}),
                    width, height));
  const std::size_t out_bytes =
      12 * static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * sizeof(__half);
  if (auto e = cudaMalloc(&scratch.output_trt, out_bytes); e != cudaSuccess)
    return cuda_refusal(e, "cudaMalloc");
  return trt;
}

// Après la validation et les cas durs : une image dont une somme de l'accumulateur f16 a débordé
// (SpanFp8Net::overflow_frames ; ses sommes ont été bornées) écarte la variante f16 : un modèle qui déborde
// déjà sur ces images déborderait souvent. Validation seule d'un paquet en f16 : refusée, le paquet se
// refait.
std::expected<void, Refusal> settle_overflow(bool validate_only, SpanFp8Net& net,
                                             std::unique_ptr<SpanFp8Net>& net16, SpanFp8Derivation& result) {
  if (validate_only && net.overflow_frames() > 0)
    return refuse(RefusalCode::VendorCallFailed,
                  "validation du SPAN FP8 : une somme de l'accumulateur f16 a débordé sur ces images");
  if (net16 && net16->overflow_frames() > 0) {
    result.scores_acc16.clear();
    result.hard_scores_acc16.clear();
    net16.reset();
  }
  return {};
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity,readability-function-size)
std::expected<SpanFp8Derivation, Refusal> TensorRtBackend::derive_span_fp8(const SpanFp8Request& request,
                                                                           Progress& progress) {
  if (!SpanFp8Net::supported_device(properties_.major, properties_.minor)) {
    return refuse(
        RefusalCode::FormatUnsupported,
        std::format("SPAN FP8 (CUTLASS) : {} (sm {}.{}) n'est pas pris, ou backend construit sans CUTLASS",
                    properties_.name, properties_.major, properties_.minor));
  }
  if ((request.calibration.empty() && !request.validate_only) || request.validation.empty())
    return refuse(RefusalCode::ShapeInvalid,
                  "dérivation du SPAN FP8 : images de calibration et de validation attendues");
  const int width = request.validation.front().width;
  const int height = request.validation.front().height;
  if (const std::string why = span_fp8::size_refusal(height, width); !why.empty())
    return refuse(RefusalCode::FormatUnsupported, "dérivation du SPAN FP8 : " + why);
  // C02-05 : les temps à la taille de travail de la lecture, la qualité sur la découpe des images.
  const int timing_width = request.timing_width > 0 ? request.timing_width : width;
  const int timing_height = request.timing_height > 0 ? request.timing_height : height;
  if (const std::string why = span_fp8::size_refusal(timing_height, timing_width); !why.empty())
    return refuse(RefusalCode::FormatUnsupported, "temps du SPAN FP8 : " + why);
  const std::size_t plane = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  for (const auto* group : {&request.calibration, &request.validation, &request.hard})
    for (const SpanStill& still : *group)
      if (still.width != width || still.height != height || still.rgb.size() != 3 * plane)
        return refuse(RefusalCode::ShapeInvalid, "dérivation du SPAN FP8 : images de tailles différentes");
  auto parsed = span_fp8::parse(request.package);
  if (!parsed) return std::unexpected(std::move(parsed.error()));
  if (auto ok = bind(); !ok) return std::unexpected(std::move(ok.error()));
  if (request.min_free_ratio > 0.0) {
    // Étape 3.6 : une préparation de fond ne prend pas la mémoire dont la lecture a besoin. Besoin estimé :
    // zone du réseau FP8 (768 o par pixel de caractéristiques) et de la référence FP16 (1 120 o), entrée et
    // deux sorties FP16, poids.
    const auto features = static_cast<double>(plane) / 4.0;
    double need = features * (768.0 + 1120.0) + static_cast<double>(plane) * 3.0 * 2.0 * 9.0 + 8.0e6;
    // Puis, pour le temps à une taille plus grande (la référence rendue) : les deux réseaux FP8 et trois
    // tampons, sans compter le moteur TensorRT, que la lecture tient déjà.
    const double timed = static_cast<double>(timing_width) * static_cast<double>(timing_height);
    need = std::max(need, timed / 4.0 * 768.0 + timed * 3.0 * 2.0 * 9.0 + 8.0e6);
    std::size_t free_bytes = 0, total_bytes = 0;
    if (const cudaError_t e = cudaMemGetInfo(&free_bytes, &total_bytes); e != cudaSuccess)
      return cuda_refusal(e, "cudaMemGetInfo");
    if (static_cast<double>(free_bytes) < request.min_free_ratio * need)
      return refuse(
          RefusalCode::GpuMemoryExhausted,
          std::format("dérivation du SPAN FP8 : {} Mo de VRAM libres, {:.0f} Mo demandés ({} × le besoin)",
                      free_bytes >> 20U, request.min_free_ratio * need / 1048576.0, request.min_free_ratio));
  }

  const auto report = [&](float fraction, const char* stage) {
    if (progress.report) progress.report(fraction, stage);
  };
  const auto cancelled = [&] { return progress.stop.stop_requested(); };
  const auto stopped = [] { return refuse(RefusalCode::Cancelled, "dérivation du SPAN FP8 interrompue"); };

  SpanFp8Weights weights = span_fp8_view(*parsed);
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string why;
  report(0.0F, "référence FP16");
  std::unique_ptr<SpanFp8Reference> reference = SpanFp8Reference::create(weights, height, width, status, why);
  if (!reference)
    return refuse(status == SpanFp8Status::OutOfMemory ? RefusalCode::GpuMemoryExhausted
                                                       : RefusalCode::VendorCallFailed,
                  "dérivation du SPAN FP8 : référence FP16 : " + why);

  Scratch scratch;
  const std::size_t in_bytes = 3 * plane * sizeof(__half);
  for (void** to : {&scratch.input, &scratch.output_ref, &scratch.output_fp8})  // les sorties : ×4 pixels
    if (auto e = cudaMalloc(to, in_bytes * (1 + 3 * std::size_t{to != &scratch.input})); e != cudaSuccess)
      return cuda_refusal(e, "cudaMalloc");
  // Étape 3.6 : le flux à la priorité la plus basse, derrière ceux de la lecture.
  int least = 0, greatest = 0;
  if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    least = 0;
  }
  if (auto e = cudaStreamCreateWithPriority(&scratch.stream, cudaStreamNonBlocking, least); e != cudaSuccess)
    return cuda_refusal(e, "cudaStreamCreate");
  const auto upload = [&](const SpanStill& still) -> std::expected<void, Refusal> {
    const std::vector<__half> half = to_half(still);
    if (auto e =
            cudaMemcpyAsync(scratch.input, half.data(), in_bytes, cudaMemcpyHostToDevice, scratch.stream);
        e != cudaSuccess)
      return cuda_refusal(e, "cudaMemcpy");
    // La copie lit un tampon de pile : on attend qu'elle ait fini avant de le rendre.
    if (auto e = cudaStreamSynchronize(scratch.stream); e != cudaSuccess)
      return cuda_refusal(e, "cudaMemcpy");
    return {};
  };

  // --- 1. calibration : les maxima des tenseurs, sur les images de calibration
  const auto total =
      static_cast<float>(request.calibration.size() + request.validation.size() + request.hard.size());
  float done = 0.0F;
  for (const SpanStill& still : request.calibration) {
    if (request.validate_only) break;  // validation seule : les échelles du paquet
    if (cancelled()) return stopped();
    if (auto ok = upload(still); !ok) return std::unexpected(std::move(ok.error()));
    if (!reference->run(scratch.stream, scratch.input, scratch.output_ref, true, why))
      return refuse(RefusalCode::VendorCallFailed, "dérivation du SPAN FP8 : " + why);
    done += 1.0F;
    report(0.05F + 0.55F * done / total, "calibration");
  }
  SpanFp8Derivation result;
  result.gpu_arch = std::format("sm_{}{}", properties_.major, properties_.minor);
  result.kernels_version = SpanFp8Net::kKernelsVersion;
  if (request.validate_only) {
    result.scales = parsed->scales;
  } else {
    float peaks[SpanFp8Reference::kPeaks];
    if (!reference->peaks(peaks, why))
      return refuse(RefusalCode::VendorCallFailed, "dérivation du SPAN FP8 : " + why);
    std::ranges::copy(peaks, result.peaks.begin());
    auto scales = span_fp8::scales_from_peaks(result.peaks, parsed->blocks.size());
    if (!scales) return std::unexpected(std::move(scales.error()));
    result.scales = *scales;
  }

  // --- 2. le réseau FP8 à ces échelles
  weights.scales = result.scales.data();
  weights.acc16 = request.validate_only && parsed->acc16;  // validation seule : la variante du paquet
  std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(weights, height, width, status, why);
  if (!net)
    return refuse(status == SpanFp8Status::OutOfMemory ? RefusalCode::GpuMemoryExhausted
                                                       : RefusalCode::VendorCallFailed,
                  "dérivation du SPAN FP8 : envoi des poids : " + why);
  weights.acc16 = true;
  // Variante f16 : un refus ici ne fait pas échouer la dérivation, elle n'est simplement pas proposée.
  std::unique_ptr<SpanFp8Net> net16 =
      request.validate_only ? nullptr : SpanFp8Net::create(weights, height, width, status, why);
  if (auto e = cudaMalloc(&scratch.workspace, static_cast<std::size_t>(net->workspace_bytes()));
      e != cudaSuccess)
    return cuda_refusal(e, "cudaMalloc");
  net->bind(scratch.workspace);
  if (net16) net16->bind(scratch.workspace);  // même zone : les deux passent l'un après l'autre

  // --- 3. validation, sur des images que la calibration n'a pas vues, puis les cas durs (étape 3.7a)
  std::vector<__half> half(3 * plane * 4);
  const auto judge_all = [&](const std::vector<SpanStill>& stills, std::vector<SpanFp8ImageScore>& scores,
                             std::vector<SpanFp8ImageScore>& scores16, const char* stage,
                             bool track) -> std::expected<void, Refusal> {
    for (const SpanStill& still : stills) {
      if (cancelled()) return stopped();
      if (auto ok = upload(still); !ok) return ok;
      if (!reference->run(scratch.stream, scratch.input, scratch.output_ref, track, why))
        return refuse(RefusalCode::VendorCallFailed, "dérivation du SPAN FP8 : " + why);
      if (!net->launch(scratch.stream, scratch.input, scratch.output_fp8, why))
        return refuse(RefusalCode::VendorCallFailed, "dérivation du SPAN FP8 : " + why);
      if (auto e = cudaStreamSynchronize(scratch.stream); e != cudaSuccess)
        return cuda_refusal(e, "exécution");
      if (auto e = cudaMemcpy(half.data(), scratch.output_ref, in_bytes * 4, cudaMemcpyDeviceToHost);
          e != cudaSuccess)
        return cuda_refusal(e, "cudaMemcpy");
      const std::vector<float> expected = to_unit(half);
      const auto score = [&](std::vector<SpanFp8ImageScore>& into) -> std::expected<void, Refusal> {
        if (auto e = cudaMemcpy(half.data(), scratch.output_fp8, in_bytes * 4, cudaMemcpyDeviceToHost);
            e != cudaSuccess)
          return cuda_refusal(e, "cudaMemcpy");
        const std::vector<float> got = to_unit(half);
        into.push_back({.psnr_db = span_fp8::psnr(expected, got),
                        .ssim = span_fp8::ssim(2 * width, 2 * height, expected, got),
                        .error_p999 = span_fp8::abs_error_quantile(expected, got, span_fp8::kErrorQuantile),
                        .dark_error_p999 = span_fp8::dark_abs_error_quantile(2 * width, 2 * height, expected,
                                                                             got, span_fp8::kErrorQuantile)});
        return {};
      };
      if (auto ok = score(scores); !ok) return ok;
      if (net16) {
        if (!net16->launch(scratch.stream, scratch.input, scratch.output_fp8, why))
          return refuse(RefusalCode::VendorCallFailed, "dérivation du SPAN FP8 (f16) : " + why);
        if (auto e = cudaStreamSynchronize(scratch.stream); e != cudaSuccess)
          return cuda_refusal(e, "exécution");
        if (auto ok = score(scores16); !ok) return ok;
      }
      done += 1.0F;
      report(0.05F + 0.55F * done / total, stage);
    }
    return {};
  };
  // Les maxima relevés aussi sur les images de validation (C02-04) ; pas sur les cas durs, synthétiques.
  if (auto ok = judge_all(request.validation, result.scores, result.scores_acc16, "validation", true); !ok)
    return std::unexpected(std::move(ok.error()));
  if (auto ok = judge_all(request.hard, result.hard_scores, result.hard_scores_acc16, "validation", false);
      !ok)
    return std::unexpected(std::move(ok.error()));
  if (auto ok = settle_overflow(request.validate_only, *net, net16, result); !ok)
    return std::unexpected(std::move(ok.error()));
  {
    float peaks[SpanFp8Reference::kPeaks];
    if (!reference->peaks(peaks, why))
      return refuse(RefusalCode::VendorCallFailed, "dérivation du SPAN FP8 : " + why);
    std::ranges::copy(peaks, result.validation_peaks.begin());
  }
  reference.reset();  // la mémoire de la référence rendue avant la mesure

  // --- 4. les temps, à la taille de travail (C02-05) : les réseaux refaits à cette taille si elle diffère
  if (timing_width != width || timing_height != height) {
    const bool acc16 = request.validate_only && parsed->acc16;
    const bool with_f16 = !request.validate_only && !result.scores_acc16.empty();
    if (auto ok = resize_nets(weights, acc16, with_f16, timing_width, timing_height, scratch, net, net16);
        !ok)
      return std::unexpected(std::move(ok.error()));
  }
  // Le SPAN FP16 de TensorRT, avec sa mémoire propre (aucune zone de voie) : la sortie de la même taille.
  std::unique_ptr<TrtEngine> trt;
  if (request.fp16) {
    auto loaded = load_fp16(*runtime_, request.fp16->path, timing_width, timing_height, scratch);
    if (!loaded) return std::unexpected(std::move(loaded.error()));
    trt = std::move(*loaded);
  }
  const SpanTimingSet set{.fp8 = net.get(),
                          .fp8_acc16 = net16.get(),
                          .trt = trt.get(),
                          .width = timing_width,
                          .height = timing_height,
                          .input = scratch.input,
                          .output_fp8 = scratch.output_fp8,
                          .output_trt = scratch.output_trt};
  auto times = time_span_set(set, scratch.stream, progress, 0.6F, 0.98F);
  if (!times) return std::unexpected(std::move(times.error()));
  result.kernels_ms = times->fp8_ms;
  result.kernels_ms_acc16 = times->fp8_acc16_ms;
  result.trt_fp16_ms = times->trt_ms;
  result.timed_size = std::format("{}x{}", timing_width, timing_height);
  result.reference = "cutlass-fp16";
  report(1.0F, "terminé");
  return result;
}

}  // namespace kirari::gpu::cuda
