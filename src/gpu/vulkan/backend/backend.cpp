#include "gpu/vulkan/backend/backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/utf8_path.h"
#include "gpu/vulkan/backend/device/family.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/checked_artifacts.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/nets/drba/fused_engine.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/backend/nets/tfix/fused_engine.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/buffer.h"
#include "lower/graph.h"
#include "onnx/drba_split.h"
#include "onnx/rife_split.h"
#include "onnx/tfix_split.h"

namespace kirari::gpu::vk {

// --- Outils communs ---

namespace {

std::unexpected<Refusal> refuse_backend(RefusalCode code, std::string text) {
  return std::unexpected(Refusal{.code = code, .detail = std::move(text)});
}

// Octets denses d'un tenseur NCHW ; refus FormatUnsupported, ShapeInvalid (dimensions hors de
// [1, 2^24], plus de 2^32 éléments).
std::expected<std::uint64_t, Refusal> dense_bytes(TensorType type, const Shape& shape) {
  if (tensor_element_bytes(type) == 0)
    return refuse_backend(RefusalCode::FormatUnsupported, "type de tenseur inconnu");
  const std::uint64_t bytes = dense_tensor_bytes(type, shape);  // la borne commune (gpu/tensor.h)
  if (bytes == 0)
    return refuse_backend(
        RefusalCode::ShapeInvalid,
        std::format("forme {}×{}×{}×{} : dimension hors de [1, 2^24] ou plus de 2^32 éléments", shape.dims[0],
                    shape.dims[1], shape.dims[2], shape.dims[3]));
  return bytes;
}

// Nom de fichier sûr pour l'identifiant d'un modèle.
std::string file_stem(std::string_view id) {
  std::string out;
  for (const char c : id) {
    const bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                      c == '-' || c == '_' || c == '.';
    out.push_back(safe ? c : '_');
  }
  return out.empty() ? std::string{"model"} : out;
}

std::uintptr_t handle_value(VkSemaphore semaphore) {
  return static_cast<std::uintptr_t>(detail::to_bits(semaphore));
}

// Tenseur alloué par alloc_tensor : son tampon, libéré à la destruction, une fois fini ce que la
// file a reçu. Un étage qui s'arrête rend ses tenseurs alors que ses dernières soumissions
// tournent encore ; un bloc vide retourne aussitôt à l'appareil (MemoryAllocator::release), et le
// GPU lirait une mémoire rendue.
class VulkanTensorBuffer final : public TensorBuffer {
 public:
  VulkanTensorBuffer(VkContext& context, Buffer buffer, TensorType type, const Shape& shape)
      : context_(context),
        buffer_(std::move(buffer)),
        tensor_{.type = type, .shape = shape, .handle = detail::handle_bits(buffer_.handle()), .offset = 0} {}
  VulkanTensorBuffer(const VulkanTensorBuffer&) = delete;
  VulkanTensorBuffer& operator=(const VulkanTensorBuffer&) = delete;
  VulkanTensorBuffer(VulkanTensorBuffer&&) = delete;
  VulkanTensorBuffer& operator=(VulkanTensorBuffer&&) = delete;
  // GPU bloqué : le tampon et sa mémoire restent en place (Buffer et MemoryAllocator le voient).
  ~VulkanTensorBuffer() override { context_.settle(); }
  const Tensor& tensor() const override { return tensor_; }

 private:
  VkContext& context_;
  Buffer buffer_;
  Tensor tensor_;
};

std::expected<net::BuildRequest, Refusal> request_of(const ModelSpec& model, const ShapeSet& shapes,
                                                     bool strict, bool unchecked) {
  if (model.precision != TensorType::F16 && model.precision != TensorType::F32) {
    return refuse_backend(RefusalCode::FormatUnsupported,
                          std::format("{} : précision entière non prise en charge", model.id));
  }
  return net::BuildRequest{.onnx = model.onnx_path,
                           .model_id = model.id,
                           .model_sha256 = model.sha256,
                           .input_shape = {shapes.opt.dims.begin(), shapes.opt.dims.end()},
                           .fp16 = model.precision == TensorType::F16,
                           .strict = strict,
                           .unchecked = unchecked};
}

// Les noms du profil GPU (sched/stage_clock.h). Un moteur qui agrandit (sortie plus haute
// que l'entrée) est le SPAN de sa source ; les autres interpolent.
std::string_view engine_role(std::span<const Tensor> inputs, std::span<const Tensor> outputs) {
  const bool upscales =
      !inputs.empty() && !outputs.empty() && outputs[0].shape.dims[2] > inputs[0].shape.dims[2];
  return upscales ? "rôle agrandissement" : "rôle interpolation";
}

std::string engine_stage(std::span<const Tensor> inputs) {
  if (inputs.empty()) return "moteur";
  const auto& d = inputs[0].shape.dims;
  return std::format("moteur {}×{}×{}", d[1], d[2], d[3]);
}

std::string fused_stage(std::string_view model, std::span<const Tensor> inputs) {
  if (inputs.empty()) return std::format("moteur {} fusionné", model);
  const auto& d = inputs[0].shape.dims;
  return std::format("moteur {} fusionné {}×{}", model, d[3], d[2]);
}

// Les moteurs fusionnés (RIFE, TemporalFix, DistilDRBA), chacun sous son nom dans le profil GPU ; rien si
// engine n'en est pas un.
std::optional<std::expected<void, Refusal>> enqueue_fused(Engine& engine, BackendQueue* queue,
                                                          StageClock* clock, std::span<const Tensor> inputs,
                                                          std::span<Tensor> outputs) {
  auto* rife = dynamic_cast<RifeFusedEngine*>(&engine);
  auto* tfix = dynamic_cast<TfixFusedEngine*>(&engine);
  auto* drba = dynamic_cast<DrbaFusedEngine*>(&engine);
  if (rife == nullptr && tfix == nullptr && drba == nullptr) return std::nullopt;
  if (queue == nullptr) {
    if (rife != nullptr) rife->drop_hint();
    return refuse_backend(RefusalCode::DeviceUnavailable, "file du backend absente");
  }
  if (rife != nullptr) {
    const StageClock::Scope role(clock, "rôle interpolation");
    const StageClock::Scope timed(clock, fused_stage("RIFE", inputs));
    return rife->enqueue(*queue, inputs, outputs);
  }
  if (tfix != nullptr) {
    const StageClock::Scope role(clock, "rôle agrandissement");
    const StageClock::Scope timed(
        clock, tfix->window() ? "TemporalFix fusionné, fenêtre" : "TemporalFix fusionné, encodeur");
    return tfix->enqueue(*queue, inputs, outputs);
  }
  const StageClock::Scope role(clock, "rôle interpolation");
  const StageClock::Scope timed(clock, fused_stage("DistilDRBA", inputs));
  return drba->enqueue(*queue, inputs, outputs);
}

// L'essai du vidage du fp16 empaqueté (KIRARI_AB_VK_F16P_FLUSH=16|32|64, registre des essais) : une variable
// de banc plutôt qu'un bit de BackendInit::trials, tous pris. Rien sans elle ; une autre valeur est écartée,
// au journal.
struct BenchFlush {
  std::uint32_t channels = 0;
  std::string_view refused;
};

BenchFlush f16p_flush_from_bench() {
  const char* value = std::getenv("KIRARI_AB_VK_F16P_FLUSH");  // env: banc
  if (value == nullptr) return {};
  const std::string_view text(value);
  for (const std::uint32_t channels : {16U, 32U, 64U})
    if (text == std::to_string(channels)) return {.channels = channels};
  return {.refused = text};
}

// Le plafond des paquets de canaux des tuiles à halo selon KIRARI_AB_VK_HALO_KC (registre des essais) : 16 ou
// 32 ; absente ou autre valeur, aucun.
std::uint32_t halo_kc_from_bench() {
  const char* value = std::getenv("KIRARI_AB_VK_HALO_KC");  // env: banc
  if (value == nullptr) return 0;
  const std::string_view text(value);
  if (text == "16") return 16;
  if (text == "32") return 32;
  return 0;
}

// Les produits float16 par paires selon KIRARI_AB_VK_F16_DOT2 (registre des essais) : « 0 » les éteint (le
// chemin d'avant, pour un ABBA), « 1 » les force ; absente ou autre valeur, le défaut.
std::optional<bool> f16_dot2_from_bench() {
  const char* value = std::getenv("KIRARI_AB_VK_F16_DOT2");  // env: banc
  if (value == nullptr) return std::nullopt;
  const std::string_view text(value);
  if (text == "0") return false;
  if (text == "1") return true;
  return std::nullopt;
}

}  // namespace

// --- Appareil adopté et ouverture ---

std::expected<AdoptedDevice, Refusal> adopted_device(const GpuDevice& render) {
  if (render.api != GpuApi::Vulkan || !render.vulkan) {
    return refuse_backend(RefusalCode::DeviceMismatch, "appareil de rendu sans description Vulkan");
  }
  const VulkanDevice& v = *render.vulkan;
  AdoptedDevice adopted{
      .get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(v.get_instance_proc_addr),
      .instance = static_cast<VkInstance>(v.instance),
      .physical_device = static_cast<VkPhysicalDevice>(v.physical_device),
      .device = static_cast<VkDevice>(v.device),
      .api_version = v.api_version,
      .queue_family = v.compute.family,
      .queue_index = v.compute.index,
      .features = static_cast<const VkPhysicalDeviceFeatures2*>(v.enabled_features),
      .extensions = v.device_extensions};
  if (v.lock_queue != nullptr && v.unlock_queue != nullptr) {
    adopted.lock_queue = [lock = v.lock_queue, context = v.queue_context, q = v.compute] {
      lock(context, q.family, q.index);
    };
    adopted.unlock_queue = [unlock = v.unlock_queue, context = v.queue_context, q = v.compute] {
      unlock(context, q.family, q.index);
    };
  }
  // Les voies en plus (V7) : les files libres qui suivent celle du backend, que le créateur de
  // l'appareil garantit (compute_lanes) ; aucune sinon, une file non créée n'existe pas.
  for (std::uint32_t lane = 1; lane <= std::min(v.compute_lanes, 2U); ++lane)
    adopted.lane_queue_indices.push_back(v.compute.index + lane);
  return adopted;
}

VulkanBackend::VulkanBackend(const BackendInit& init, BackendOptions options)
    : log_(init.log), cache_dir_(init.cache_dir), options_(std::move(options)) {
  // Le lecteur le demande par BackendInit (--profile-dispatches), les tests par BackendOptions (A45-08).
  options_.profile_dispatches = options_.profile_dispatches || init.profile_dispatches;
  options_.strict_precision = options_.strict_precision || (init.trials & kStrictPrecision) != 0;
  options_.tuner.verify = options_.tuner.verify && init.kernel_check;
  // La référence du verdict des noyaux natifs : noyaux de référence partout, sans autotuner ni porte, dans un
  // cache à part pour qu'un artefact de lecture ne la remplace jamais.
  if ((init.trials & kReferenceKernels) != 0) {
    reference_ = true;
    options_.autotune = false;
    if (!cache_dir_.empty()) cache_dir_ /= "reference";
  }
  // Les temporaires d'une écriture coupée (lecteur tué pendant une construction) ne s'accumulent pas.
  if (cache_dir_.empty()) return;
  if (const int purged = net::purge_stale_temporaries(cache_dir_ / "vulkan"); purged > 0)
    log(BackendLogLevel::Info, std::format("cache Vulkan : {} fichiers temporaires anciens retirés", purged));
}

VulkanBackend::~VulkanBackend() {
  kernels_.reset();                                           // attend la file, rend images et vues
  if (queue_ && context_) context_->settle(queue_->lasts());  // la dernière soumission de chaque voie
  save_pipelines();
}

void VulkanBackend::save_pipelines() {
  if (!pipelines_ || pipeline_cache_file_.empty()) return;
  const std::scoped_lock lock(pipelines_saved_mutex_);
  const std::vector<std::byte> bytes = seal_pipeline_cache(pipelines_->serialize());
  // Écrit dès qu'il a grandi, pas seulement à la fermeture : un plantage après un autotune ne le perd pas.
  if (bytes.size() <= pipelines_saved_) return;
  if (net::write_file(pipeline_cache_file_, bytes))
    pipelines_saved_ = bytes.size();
  else
    log(BackendLogLevel::Warn, "cache de pipelines non écrit");  // un cache perdu se refait
}

std::expected<std::unique_ptr<VulkanBackend>, Refusal> VulkanBackend::create(const BackendInit& init,
                                                                             BackendOptions options) {
  std::unique_ptr<VulkanBackend> backend(new VulkanBackend(init, std::move(options)));
  if (auto ok = backend->open(init); !ok) return std::unexpected(ok.error());
  return backend;
}

std::expected<void, Refusal> VulkanBackend::open(const BackendInit& init) {
  if (init.render != nullptr) {
    auto adopted = adopted_device(*init.render);
    if (!adopted) return std::unexpected(adopted.error());
    auto context = VkContext::adopt(std::move(*adopted));
    if (!context) return std::unexpected(context.error());
    context_ = std::move(*context);
  } else {
    auto context = VkContext::create({.validation = options_.validation,
                                      .validation_sink = options_.validation_sink,
                                      .cooperative_matrix = true,
                                      .alias_lanes = options_.alias_lanes,
                                      .queue = options_.queue});
    if (!context) return std::unexpected(context.error());
    context_ = std::move(*context);
  }
  auto memory = MemoryAllocator::create(*context_, device_limits(*context_));
  if (!memory) return std::unexpected(memory.error());
  memory_ = std::move(*memory);
  // Le cache de pipelines du pilote revient d'un lancement à l'autre : le pilote écarte lui-même
  // des octets qui ne sont pas les siens (autre appareil ou autre version).
  if (!cache_dir_.empty()) {
    const DeviceCaps& caps = context_->caps();
    pipeline_cache_file_ =
        cache_dir_ / "vulkan" / std::format("pipelines-{:04x}-{:04x}.bin", caps.vendor_id, caps.device_id);
  }
  // Un fichier abîmé (tronqué, autre appareil, somme fausse) ne passe plus au pilote : cache vide, fichier
  // effacé (P2.17). Certains pilotes refusaient de démarrer sur ces octets.
  std::vector<std::byte> saved;
  if (!pipeline_cache_file_.empty()) {
    if (auto bytes = net::read_file(pipeline_cache_file_)) {
      const DeviceCaps& caps = context_->caps();
      const std::span<const std::byte> driver =
          open_pipeline_cache(*bytes, caps.vendor_id, caps.device_id, caps.pipeline_cache_uuid);
      if (driver.empty()) {
        log(BackendLogLevel::Warn, "cache de pipelines illisible : effacé");
        std::error_code removed;
        std::filesystem::remove(pipeline_cache_file_, removed);
      } else {
        saved.assign(driver.begin(), driver.end());
        pipelines_saved_ = bytes->size();
      }
    }
  }
  auto pipelines = PipelineCache::create(*context_, saved);
  if (!pipelines) return std::unexpected(pipelines.error());
  pipelines_ = std::move(*pipelines);
  auto queue = BackendQueue::create(*context_);
  if (!queue) return std::unexpected(queue.error());
  BackendQueue& made = queue_.emplace(std::move(*queue));
  profile_ = profile_device(*context_);
  take_trials(init.trials);
  // Les artefacts d'une version précédente du pilote ou de l'abaissement ne se relisent plus : un dossier où
  // le même réseau restait jusqu'à huit fois (737 Mo sur une RTX 4070 Ti).
  if (!cache_dir_.empty()) {
    if (const net::Purged purged = net::purge_stale_artifacts(cache_dir_ / "vulkan", profile_);
        purged.files > 0)
      log(BackendLogLevel::Info, std::format("cache Vulkan : {} artefacts périmés retirés ({:.1f} Mo)",
                                             purged.files, static_cast<double>(purged.bytes) / 1e6));
  }
  kernels_ = std::make_unique<VulkanKernelOps>(*context_, *memory_, *pipelines_, made);
  log(BackendLogLevel::Info,
      std::format(
          "backend Vulkan : {}, famille {}, unités matricielles {}{}{}", context_->caps().device_name,
          name(profile_.family),
          profile_.target.matrix_units ? "utilisées"
          : profile_.target.matrix_m8  ? "en tuiles 8×16×16 (coopmat_m8, retenue par l'autotuner seul)"
                                       : "non utilisées",
          !profile_.matrix_hardware ? ""
          : !profile_.matrix_allowed
              ? std::format(" (présentes, exclues : {})",
                            matrix_units_excluded(profile_.family, profile_.driver).value_or("?"))
          : profile_.matrix_unlisted ? " (famille inconnue : vérifiées par l'autotuner, jamais par défaut)"
                                     : "",
          profile_.matrix_shapes.empty() ? ""
                                         : std::format(" ; tuiles du pilote : {}", profile_.matrix_shapes)));
  if (options_.autotune) settle_tables();
  return {};
}

// Les essais de l'outil : sans matrices coopératives (--vk-no-matrix), tuiles 8 × 16 × 16 (--vk-coopmat-m8),
// autotuner entier (--vk-autotune), SPAN INT8 en dot4 (--vk-int8-dot4), poids en colonnes
// (--vk-weights-columns) ; le vidage du fp16 empaqueté par sa variable de banc (KIRARI_AB_VK_F16P_FLUSH) ;
// les produits float16 par paires, par défaut sous RADV, éteints ou forcés par KIRARI_AB_VK_F16_DOT2.
void VulkanBackend::take_trials(std::uint32_t trials) {
  if ((trials & kTrialVkNoMatrix) != 0) drop_matrices(profile_);
  if ((trials & kTrialVkCoopmatM8) == 0 && drop_matrix_m8(profile_))
    log(BackendLogLevel::Info, "coopmat_m8 fermée sans --vk-coopmat-m8 (jamais mesurée sur Xe2)");
  if ((trials & kTrialVkWeightsColumns) != 0) {
    log(BackendLogLevel::Info,
        allow_weights_columns(profile_)
            ? "--vk-weights-columns : poids des matrices rangés en colonnes"
            : std::format("--vk-weights-columns : sans effet sur la famille {}", name(profile_.family)));
  }
  take_lowering_recipes(profile_);  // device/profile.h
  if (const std::uint32_t kc = halo_kc_from_bench(); kc != 0) {
    set_halo_kc_max(profile_, kc);
    log(BackendLogLevel::Info,
        std::format("KIRARI_AB_VK_HALO_KC : paquets des tuiles à halo de {} canaux au plus", kc));
  }
  if (const BenchFlush flush = f16p_flush_from_bench(); flush.channels != 0) {
    set_f16p_flush(profile_, flush.channels);
    log(BackendLogLevel::Info,
        std::format("KIRARI_AB_VK_F16P_FLUSH : sommes float16 du direct empaqueté vidées tous les {} canaux",
                    flush.channels));
  } else if (!flush.refused.empty()) {
    log(BackendLogLevel::Warn,
        std::format("KIRARI_AB_VK_F16P_FLUSH={} écartée : 16, 32 ou 64", flush.refused));
  }
  take_f16_dot2(f16_dot2_from_bench());
  int8_dot4_ = (trials & kTrialVkInt8Dot4) != 0;
  if ((trials & kTrialVkAutotune) != 0) {
    options_.tuner.mode = net::TuneMode::Full;
    remeasure_ = true;
  }
}

// Les Conv en produits float16 par paires (Target::f16_dot2 : tuiles et direct), avec le calcul en float16.
// Par défaut là où l'appareil a activé VK_VALVE_shader_mixed_float_dot_product (RADV, RDNA 2 et suivantes :
// ABBA sur RX 6500, DistilDRBA −13 % seul, −22 % derrière TemporalFix). En GLSL ordinaire sous un pilote AMD
// qui ne l'a pas, seulement forcé (KIRARI_AB_VK_F16_DOT2=1) : son compilateur fond le motif sur RDNA 3
// (amdllpc), jamais mesuré sur une carte. Clés à part (artefacts et cache de l'autotuner), mêmes tables : la
// variante garde les réglages des tuiles.
void VulkanBackend::take_f16_dot2(std::optional<bool> bench) {
  if (bench == false) {
    log(BackendLogLevel::Info, "KIRARI_AB_VK_F16_DOT2=0 : produits float16 par paires éteints");
    return;
  }
  const bool extension = context_->caps().enabled.mixed_float_dot;
  const bool glsl = bench == true && !extension && profile_.driver == DriverKind::AmdProprietary;
  if (!vk::take_f16_dot2(profile_, extension, glsl)) {
    if (bench == true)
      log(BackendLogLevel::Warn,
          "KIRARI_AB_VK_F16_DOT2=1 : sans effet, ni VK_VALVE_shader_mixed_float_dot_product ni "
          "pilote AMD, ou fp16 absent");
    return;
  }
  log(BackendLogLevel::Info,
      glsl ? "Conv en produits float16 par paires en GLSL, fusion laissée au compilateur "
             "AMD (KIRARI_AB_VK_F16_DOT2=1)"
           : "Conv en produits float16 par paires (VK_VALVE_shader_mixed_float_dot_product)");
}

// La table de la famille au journal. Rien ne se mesure sans --vk-autotune, table ou non : une famille sans
// table prend les rangs de sa voisine, puis le choix déduit de sa règle (tune/deduced.h). Mesurer chaque
// couche demandait des minutes par réseau et, à 1080p, des dizaines de Go de mémoire vive.
void VulkanBackend::settle_tables() {
  const net::PresetSelection tables =
      net::select_presets(net::preset_tables(), profile_.family, profile_.driver,
                          net::candidate_set(profile_.target), net::kLoweringVersion);
  for (const std::string& line : tables.ignored) log(BackendLogLevel::Info, line);
  log(BackendLogLevel::Info, remeasure_ ? "--vk-autotune : chaque couche se mesure, tables écartées"
                                        : net::describe(tables, profile_.family));
  if (!options_.tuner.verify)
    log(BackendLogLevel::Info, "noyaux non vérifiés (case décochée) : sommes en float seulement, sans porte");
}

// --- Capacités ---

void VulkanBackend::log(BackendLogLevel level, std::string_view message) const {
  if (log_) log_(level, message);
}

BackendCaps VulkanBackend::capabilities() const {
  const DeviceCaps& caps = context_->caps();
  return {
      .name = "vulkan",
      .device_name = caps.device_name,
      .driver_version = caps.driver_info,
      .fp16 = profile_.target.f16_storage,
      // Les matrices coopératives INT8 (s8 → s32) : les graphes Q/DQ INT8 (onnx_quant.h), là où elles
      // vont plus vite que le float16 (device/family.h, int8_graphs_allowed) ; sans tuiles, les produits
      // dot4 (int8_dot4_graphs_allowed), le socle des cartes sans matrices coopératives, sur essai seulement
      // (--vk-int8-dot4) : jamais mesuré sur l'une d'elles, le cran Performance y laissait la lecture presque
      // figée sur une RX 6500.
      .int8 = (profile_.target.matrix_i8 && int8_graphs_allowed(profile_.family)) ||
              (int8_dot4_ && profile_.target.int_dot4 && int8_dot4_graphs_allowed(profile_.family)),
      // Les noyaux de colle lisent et écrivent des tenseurs FP16.
      .rife_fused = profile_.target.f16_storage,
      .drba_fused = profile_.target.f16_storage,
      // Les deux graphes de GMFSS passent par le chemin réseau générique, l’éclatement par CAS.
      .gmfss = profile_.target.f16_storage,
      .matrix_units = profile_.target.matrix_units,
      .lanes = queue_ ? queue_->lanes() : 1,
      // warp_blend_ring et warp_blend_poses_ring : le warp écrit le slot, comme write_ring.
      .ring_targets = true};
}

DeviceMatch VulkanBackend::match(const DeviceUuid& render_device) const {
  return render_device == context_->uuid() ? DeviceMatch::Same : DeviceMatch::Different;
}

// --- Construction et porte de qualité ---

std::expected<net::BuildRequest, Refusal> VulkanBackend::request_for(const ModelSpec& model,
                                                                     const ShapeSet& shapes) const {
  return request_of(model, shapes, options_.strict_precision, !options_.tuner.verify);
}

std::expected<Artifact, Refusal> VulkanBackend::build(const ModelSpec& model, const ShapeSet& shapes,
                                                      Progress& progress) {
  if (cache_dir_.empty())
    return refuse_backend(RefusalCode::CacheIo, "aucun dossier de cache pour les artefacts");
  if (progress.stop.stop_requested()) return refuse_backend(RefusalCode::Cancelled, "construction annulée");
  if (onnx::is_rife_fused_manifest(model.onnx_path)) return build_rife_fused(model, shapes, progress);
  if (onnx::is_drba_fused_manifest(model.onnx_path)) return build_drba_fused(model, shapes, progress);
  if (onnx::is_tfix_fused_manifest(model.onnx_path)) return build_tfix_fused(model, shapes, progress);
  auto request = request_of(model, shapes, options_.strict_precision, !options_.tuner.verify);
  if (!request) return std::unexpected(request.error());
  return build_request(model, *request, progress);
}

std::expected<Artifact, Refusal> VulkanBackend::build_request(const ModelSpec& model,
                                                              const net::BuildRequest& request,
                                                              Progress& progress) {
  const std::uint64_t key = net::artifact_key(request, profile_);
  Artifact artifact{
      .cache_key = std::format("{:016x}", key),
      .path = cache_dir_ / "vulkan" / std::format("{}-{:016x}.ajpvk", file_stem(model.id), key)};
  // Un artefact déjà construit et toujours valable pour cet appareil et ces shaders sert tel quel, sauf sous
  // --vk-autotune, qui remesure ce que les tables avaient choisi. Rien ne s'abaisse ici : load le fait, une
  // fois, pour ranger les poids.
  if (auto bytes = net::read_file(artifact.path); bytes && !remeasure_) {
    if (auto data = net::deserialize(*bytes); data && net::check_artifact(*data, profile_)) {
      artifact.reduced = data->notice;  // dit à chaque lancement, pas seulement à la construction (C45-01)
      artifact.reused = true;
      const std::size_t size = bytes->size();
      net::CheckedArtifacts::shared().keep(artifact.path, profile_.key, std::move(*data), size);  // C45-07
      return artifact;
    }
  }
  const auto started = std::chrono::steady_clock::now();  // A45-12 : la durée se lit au journal
  std::optional<net::Autotuner> tuner;
  if (options_.autotune) {
    net::TunerOptions tuning = options_.tuner;
    tuning.strict = request.strict;
    tuner.emplace(*context_, *memory_, *pipelines_, profile_, cache_dir_ / "vulkan" / "autotune.tsv", tuning);
  }
  auto data =
      net::build_network(request, profile_, tuner ? &*tuner : nullptr, progress.report, progress.stop);
  if (!data) return std::unexpected(data.error());
  if (reference_) {
    if (auto ok = to_reference_kernels(*data); !ok) return std::unexpected(ok.error());
  }
  if (tuner) {
    for (const std::string& line : tuner->decisions()) log(BackendLogLevel::Debug, model.id + " : " + line);
  }
  // « Vérifier les noyaux » décoché : pas de porte, l'autotuner n'a gardé que des sommes en float.
  if (tuner && options_.tuner.verify) {
    auto verdict = gate(model, *data, tuner ? &*tuner : nullptr, &progress, request.strict);
    if (!verdict) return std::unexpected(verdict.error());
    // Les rangs d'une table sont relevés couche par couche : chacun concorde seul, leur somme peut sortir
    // trop loin du calcul en float. RIFE 4.25 sous une table relevée en entier (RTX 4070 Ti) : encodeur aux
    // noyaux de référence, bloc 3 en sommes float, 4,91 → 5,47 ms par image.
    if (*verdict != net::GateVerdict::Keep && tuner->from_table() + tuner->from_neighbour() > 0) {
      if (auto ok = without_table(model, request, *data, *verdict, progress); !ok)
        return std::unexpected(ok.error());
    }
  }
  // Après une perte de l'appareil, les vérifications des couches ont échoué et chacune a repris son noyau
  // direct : un tel moteur ne s'écrit pas, la construction se refait au lancement suivant.
  if (context_->lost())
    return std::unexpected(Refusal{RefusalCode::DeviceLost,
                                   std::format("{} : appareil perdu pendant la construction", model.id)});
  if (auto ok = net::write_file(artifact.path, net::serialize(*data)); !ok)
    return std::unexpected(ok.error());
  save_pipelines();  // les pipelines de l'autotune et de la porte
  artifact.reduced = data->notice;
  if (progress.report) progress.report(1.0F, "terminé");
  log(BackendLogLevel::Info,
      std::format("{} construit en {:.1f} s : {} nœuds, {} dispatchs{}", model.id,
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
                  data->graph.nodes.size(), data->dispatches.size(),
                  tuner
                      ? std::format(", {} couches mesurées, {} de la table, {} de la voisine, {} par défaut, "
                                    "{} variantes écartées (sortie discordante), "
                                    "{} dès leur sondage, {} choix revérifiés sous ce pilote ({}, {})",
                                    tuner->measured(), tuner->from_table(), tuner->from_neighbour(),
                                    tuner->defaulted(), tuner->rejected(), tuner->pruned(),
                                    tuner->reverified(), name(profile_.family), profile_.driver_build)
                      : ""));
  return artifact;
}

// Le direct de chaque couche, sommes en float (net::reference_choices) : la référence du verdict.
std::expected<void, Refusal> VulkanBackend::to_reference_kernels(net::ArtifactData& data) const {
  auto reference = net::reference_choices(data.graph, profile_.target);
  if (!reference) return std::unexpected(reference.error());
  auto program = net::lower(data.graph, *reference, profile_.target);
  if (!program) return std::unexpected(program.error());
  data.choices = std::move(*reference);
  data.dispatches = std::move(program->dispatches);
  data.shaders = net::shader_hashes(data.dispatches);
  return {};
}

std::expected<net::GateVerdict, Refusal> VulkanBackend::gate(const ModelSpec& model, net::ArtifactData& data,
                                                             const net::Autotuner* tuner,
                                                             const Progress* progress,
                                                             std::optional<bool> strict) {
  data.notice = {};
  // Les noyaux de référence partout, quand les choix de l'autotuner ne peuvent pas être vérifiés.
  const auto to_reference = [&](std::string_view why) -> std::expected<net::GateVerdict, Refusal> {
    log(BackendLogLevel::Warn, std::format("{} : {}, noyaux de référence partout", model.id, why));
    if (auto ok = to_reference_kernels(data); !ok) return std::unexpected(ok.error());
    return net::GateVerdict::Reference;
  };
  const net::GateWatch watch{.stop = progress != nullptr ? progress->stop : std::stop_token{},
                             .report = progress != nullptr ? progress->report : nullptr,
                             .from = 0.95F,
                             .to = 1.0F};
  auto gated = net::gate_network(*context_, *memory_, *pipelines_, data.graph, data.choices, profile_.target,
                                 watch, strict.value_or(options_.strict_precision));
  // Un arrêt traverse la porte (C45-02), de même qu'un réseau que ses valeurs non finies empêchent de juger
  // (C45-04) et qu'un appareil perdu : rien de cela ne se règle par les noyaux de référence, qu'un artefact
  // garderait ensuite pour de bon (RX 6500 : SPAN en 1080p repris à 1,26 s par image au lieu de 0,4 s).
  if (!gated &&
      (gated.error().code == RefusalCode::Cancelled || gated.error().code == RefusalCode::GraphInvalid ||
       gated.error().code == RefusalCode::DeviceLost))
    return std::unexpected(gated.error());
  if (!gated) return to_reference(std::format("porte de bout en bout non jouée ({})", gated.error().detail));
  if (!gated->unjudged.empty()) {
    log(BackendLogLevel::Warn,
        std::format("{} : porte jugée sans le calcul en float ({}), contre les noyaux de "
                    "référence",
                    model.id, gated->unjudged));
  }
  if (gated->fallback.empty()) {
    log(BackendLogLevel::Info,
        gated->against_float
            ? std::format(
                  "{} : porte de bout en bout passée ({:.1f} dB contre le calcul en float, {:.1f} dB aux "
                  "noyaux de référence)",
                  model.id, gated->db, gated->floor_db)
            : std::format("{} : porte de bout en bout passée (écart {:.4f})", model.id, gated->drift));
    // Une perte de qualité consentie à la vitesse se dit, chiffrée avec son gain (B45-01).
    const auto measured = tuner ? std::span(tuner->reduced()) : std::span<const net::ReducedChoice>();
    if (const std::string notice = net::reduced_precision_notice(model.id, data.choices, *gated, measured);
        !notice.empty())
      log(BackendLogLevel::Warn, notice);
    // Et à l'écran : l'artefact le garde pour les lancements suivants (C45-01).
    data.notice = net::precision_notice(data.choices, *gated, measured);
    return gated->verdict;
  }
  auto program = net::lower(data.graph, gated->choices, profile_.target);
  if (!program) return to_reference(std::format("repli de la porte refusé ({})", program.error().detail));
  log(BackendLogLevel::Warn,
      std::format("{} : sortie du réseau trop loin de la référence, {}", model.id, gated->fallback));
  data.choices = std::move(gated->choices);
  data.dispatches = std::move(program->dispatches);
  data.shaders = net::shader_hashes(data.dispatches);
  return gated->verdict;
}

std::expected<void, Refusal> VulkanBackend::without_table(const ModelSpec& model,
                                                          const net::BuildRequest& request,
                                                          net::ArtifactData& data, net::GateVerdict verdict,
                                                          Progress& progress) {
  net::TunerOptions tuning = options_.tuner;
  tuning.strict = request.strict;
  net::Autotuner deduced(*context_, *memory_, *pipelines_, profile_, cache_dir_ / "vulkan" / "autotune.tsv",
                         tuning, std::span<const net::PresetTable>{});
  // La barre reste où la porte l'a laissée : la reconstruction ne la fait pas repartir de zéro.
  Progress quiet{.report = nullptr, .stop = progress.stop};
  auto other = net::build_network(request, profile_, &deduced, nullptr, progress.stop);
  std::expected<net::GateVerdict, Refusal> other_verdict =
      other ? gate(model, *other, &deduced, &quiet, request.strict)
            : std::expected<net::GateVerdict, Refusal>(std::unexpected(other.error()));
  if (!other_verdict) {
    const RefusalCode code = other_verdict.error().code;
    if (code == RefusalCode::Cancelled || code == RefusalCode::DeviceLost)
      return std::unexpected(other_verdict.error());
    log(BackendLogLevel::Warn, std::format("{} : choix déduits non construits ({}), ceux de la table gardés",
                                           model.id, other_verdict.error().detail));
    return {};
  }
  // À égalité, la table : ses rangs sont mesurés, les choix déduits ne le sont pas.
  if (*other_verdict >= verdict) {
    log(BackendLogLevel::Info,
        std::format("{} : choix déduits pas mieux reçus par la porte, ceux de la table gardés", model.id));
    return {};
  }
  log(BackendLogLevel::Info,
      std::format("{} : choix de la table refusés ensemble par la porte, choix déduits gardés", model.id));
  data = std::move(*other);
  return {};
}

// --- Chargement d'un moteur ---

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load(const Artifact& artifact) {
  if (rife_fused_artifact_key_parse(artifact.cache_key)) return load_rife_fused(artifact);
  if (drba_fused_artifact_key_parse(artifact.cache_key)) return load_drba_fused(artifact);
  if (tfix_fused_artifact_key_parse(artifact.cache_key)) return load_tfix_fused(artifact);
  // Celui que build() vient de vérifier, par cette instance ou une autre du module : ni relu ni désérialisé
  // (C45-07). La vérification se refait, pour le profil de cette instance.
  std::optional<net::ArtifactData> taken = net::CheckedArtifacts::shared().take(artifact.path, profile_.key);
  if (taken && !net::check_artifact(*taken, profile_)) taken.reset();
  std::expected<net::ArtifactData, Refusal> data = std::unexpected(Refusal{RefusalCode::CacheIo, "artefact"});
  if (taken) {
    data = std::move(*taken);
  } else {
    auto bytes = net::read_file(artifact.path);
    if (!bytes) return std::unexpected(bytes.error());
    data = net::deserialize(*bytes);
    if (!data) return std::unexpected(data.error());
    if (auto ok = net::check_artifact(*data, profile_); !ok) return std::unexpected(ok.error());
  }
  auto program = net::lower(data->graph, data->choices, profile_.target);
  if (!program) return std::unexpected(program.error());
  // Mêmes graphe, choix, appareil et shaders, mais un abaissement qui a changé sans changer de
  // version : le programme d'aujourd'hui sert, et l'artefact est réécrit pour lui.
  if (std::vector<net::ShaderHash> shaders = net::shader_hashes(program->dispatches);
      program->dispatches != data->dispatches || shaders != data->shaders) {
    log(BackendLogLevel::Warn, std::format("{} : programme refait autrement qu'à sa construction, artefact "
                                           "réécrit",
                                           core::to_utf8(artifact.path.filename())));
    data->dispatches = program->dispatches;
    data->shaders = std::move(shaders);
    // Un programme que la porte n'a jamais vu ne sert pas sans elle (A45-13) : elle rejoue comme à la
    // construction, et son repli éventuel (noyaux de référence) donne le programme chargé.
    if (options_.autotune && options_.tuner.verify) {
      if (auto ok = gate(ModelSpec{.id = core::to_utf8(artifact.path.stem())}, *data); !ok)
        return std::unexpected(ok.error());
      if (data->dispatches != program->dispatches) {
        program = net::lower(data->graph, data->choices, profile_.target);
        if (!program) return std::unexpected(program.error());
      }
    }
    if (auto ok = net::write_file(artifact.path, net::serialize(*data)); !ok)
      log(BackendLogLevel::Warn, ok.error().detail);
  }
  net::NetEngineOptions engine_options{.profile_dispatches = options_.profile_dispatches};
  // Le journal est copié, pas le backend : le moteur écrit son tableau à sa destruction.
  if (options_.profile_dispatches && log_) {
    engine_options.log = [log = log_](std::string_view text) { log(BackendLogLevel::Info, text); };
  }
  auto engine = net::NetEngine::create(*context_, *memory_, *pipelines_, std::move(data->graph),
                                       std::move(*program), std::move(engine_options));
  if (!engine) return std::unexpected(engine.error());
  save_pipelines();
  return std::make_unique<VulkanEngine>(std::move(*engine));
}

// --- Tenseurs, soumission et barrières ---

std::expected<std::unique_ptr<TensorBuffer>, Refusal> VulkanBackend::alloc_tensor(TensorType type,
                                                                                  const Shape& shape) {
  auto dense = dense_bytes(type, shape);
  if (!dense) return std::unexpected(dense.error());
  // Arrondi à 4 octets : les noyaux lisent et écrivent des mots de 32 bits.
  const std::uint64_t bytes = (*dense + 3) / 4 * 4;
  auto buffer = Buffer::create(*context_, *memory_, bytes, MemoryUse::Device);
  if (!buffer) return std::unexpected(buffer.error());
  return std::make_unique<VulkanTensorBuffer>(*context_, std::move(*buffer), type, shape);
}

std::expected<void, Refusal> VulkanBackend::enqueue(Engine& engine, std::span<const Tensor> inputs,
                                                    std::span<Tensor> outputs) {
  // Le profil GPU (sched/stage_clock.h) : le moteur, et son rôle.
  StageClock* clock = kernels_ ? kernels_->clock() : nullptr;
  if (auto fused = enqueue_fused(engine, queue_ ? &*queue_ : nullptr, clock, inputs, outputs)) return *fused;
  auto* vulkan = dynamic_cast<VulkanEngine*>(&engine);
  if (vulkan == nullptr) return refuse_backend(RefusalCode::InputMismatch, "moteur d'un autre backend");
  net::NetEngine& net = vulkan->net();
  const lower::Graph& graph = net.graph();
  if (inputs.size() != graph.inputs.size() || outputs.size() != graph.outputs.size()) {
    return refuse_backend(RefusalCode::InputMismatch,
                          std::format("{} entrées et {} sorties, {} et {} attendues", inputs.size(),
                                      outputs.size(), graph.inputs.size(), graph.outputs.size()));
  }
  // Chaque tenseur a le type et la forme NCHW de son entrée ou de sa sortie dans le graphe.
  const std::span<BufferView> views = vulkan->io_views();
  std::size_t at = 0;
  const auto check = [&](const Tensor& t, lower::TensorId id) -> std::expected<void, Refusal> {
    const lower::Tensor& want = graph.tensors[id];
    const TensorType type = want.type == lower::DataType::F16 ? TensorType::F16 : TensorType::F32;
    const bool shape_ok = want.dims.size() == 4 && std::ranges::equal(want.dims, t.shape.dims);
    if (t.type != type || !shape_ok || t.handle == 0) {
      return refuse_backend(
          RefusalCode::InputMismatch,
          std::format("{} : tenseur {} {}, {} {} attendu", want.name,
                      t.type == TensorType::F16 ? "F16" : "F32",
                      lower::format_dims(lower::Dims(t.shape.dims.begin(), t.shape.dims.end())),
                      type == TensorType::F16 ? "F16" : "F32", lower::format_dims(want.dims)));
    }
    views[at++] = {
        .buffer = detail::to_buffer(t.handle), .offset = t.offset, .size = lower::storage_bytes(want)};
    return {};
  };
  for (std::size_t k = 0; k < inputs.size(); ++k) {
    if (auto ok = check(inputs[k], graph.inputs[k]); !ok) return ok;
  }
  for (std::size_t k = 0; k < outputs.size(); ++k) {
    if (auto ok = check(outputs[k], graph.outputs[k]); !ok) return ok;
  }
  auto recording = net.recording(views.first(inputs.size()), views.subspan(inputs.size(), outputs.size()));
  if (!recording) return std::unexpected(recording.error());
  if (!queue_) return refuse_backend(RefusalCode::DeviceUnavailable, "file du backend absente");
  const StageClock::Scope role(clock, engine_role(inputs, outputs));
  const StageClock::Scope timed(clock, engine_stage(inputs));
  return queue_->submit(**recording);
}

std::expected<Fence, Refusal> VulkanBackend::signal() {
  if (!queue_) return refuse_backend(RefusalCode::DeviceUnavailable, "file du backend absente");
  // Toutes les voies jointes : la barrière suit tout ce qui a été soumis.
  auto last = queue_->joined();
  if (!last) return std::unexpected(last.error());
  if (auto ok = queue_->flush(); !ok) return std::unexpected(ok.error());  // attendu ailleurs
  return Fence{.handle = handle_value(last->semaphore), .value = last->value};
}

std::expected<void, Refusal> VulkanBackend::wait(const Fence& fence) {
  if (fence.handle == 0) return {};
  if (!queue_) return refuse_backend(RefusalCode::DeviceUnavailable, "file du backend absente");
  queue_->wait({.semaphore = detail::to_semaphore(fence.handle), .value = fence.value});
  return {};
}

}  // namespace kirari::gpu::vk
