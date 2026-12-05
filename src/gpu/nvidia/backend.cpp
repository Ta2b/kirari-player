#include "gpu/nvidia/backend.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cuda.h>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#endif

#include "core/utf8_path.h"
#include "gpu/gmfss_trials.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/cuda_warn.h"
#include "gpu/nvidia/nets/artcnn/engine.h"
#include "gpu/nvidia/nets/drba/engine.h"
#include "gpu/nvidia/nets/gmfss/engine.h"
#include "gpu/nvidia/nets/rife/engine.h"
#include "gpu/nvidia/nets/span/engine.h"
#include "gpu/nvidia/nets/tfix/tfix_fused_engine.h"
#include "gpu/nvidia/sched/activations.h"
#include "gpu/rife_trials.h"
#include "onnx/drba_split.h"
#include "onnx/gmfss_fused.h"
#include "onnx/gmfss_pair_split.h"
#include "onnx/rife_split.h"
#include "onnx/tfix_split.h"

namespace kirari::gpu::cuda {
namespace {
#ifdef _WIN32
// Ordonnancement GPU matériel (HAGS) : HwSchMode 2 dans le registre. Sans lui, WDDM garde les lancements
// dans un lot logiciel que seule une interrogation du flux pousse (push_launches).
std::string hags_state() {
  DWORD mode = 0;
  DWORD size = sizeof(mode);
  const LSTATUS status =
      RegGetValueW(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers", L"HwSchMode",
                   RRF_RT_REG_DWORD, nullptr, &mode, &size);
  // Sans valeur HwSchMode, Windows suit son choix par défaut (actif sur Windows 11 pour une carte qui le
  // prend en charge) : personne n'a touché au réglage. Le lecteur force l'envoi à chaque étape dans tous les
  // cas (push_launches) : l'état ne sert qu'au journal.
  if (status == ERROR_FILE_NOT_FOUND)
    return "ordonnancement GPU matériel (HAGS) : réglage par défaut du système (HwSchMode absent)";
  if (status != ERROR_SUCCESS) return "ordonnancement GPU matériel (HAGS) : état illisible";
  return mode == 2 ? "ordonnancement GPU matériel (HAGS) : actif"
                   : "ordonnancement GPU matériel (HAGS) : inactif, envoi WDDM forcé à chaque étape";
}
#endif
}  // namespace

namespace {

// Le contexte primaire est partagé avec NVDEC (FFmpeg, AV_CUDA_USE_PRIMARY_CONTEXT), qui le
// veut en attente bloquante (CU_CTX_SCHED_BLOCKING_SYNC) et refuse un contexte déjà actif avec
// d'autres drapeaux. Le runtime l'active avec les siens (cudaInitDevice ignore ce drapeau) :
// on les pose par l'API pilote avant toute activation.
std::expected<void, Refusal> share_primary_context(int ordinal) {
  if (const CUresult r = cuInit(0); r != CUDA_SUCCESS) {
    return refuse(RefusalCode::LibraryUnavailable, std::format("cuInit : erreur {}", static_cast<int>(r)));
  }
  CUdevice device = 0;
  unsigned flags = 0;
  int active = 0;
  if (cuDeviceGet(&device, ordinal) != CUDA_SUCCESS ||
      cuDevicePrimaryCtxGetState(device, &flags, &active) != CUDA_SUCCESS) {
    return refuse(RefusalCode::VendorCallFailed, "cuDevicePrimaryCtxGetState");
  }
  // Le mode d'ordonnancement seul : un autre bit (carte hôte, mémoire locale) ne gêne pas NVDEC.
  constexpr unsigned kSchedMask = 0x7;
  if ((flags & kSchedMask) == CU_CTX_SCHED_BLOCKING_SYNC) return {};
  if (active != 0) {
    return refuse(
        RefusalCode::DeviceMismatch,
        std::format("contexte CUDA primaire déjà actif avec les drapeaux {:#x} : NVDEC le refuserait",
                    flags));
  }
  if (const CUresult r = cuDevicePrimaryCtxSetFlags(device, CU_CTX_SCHED_BLOCKING_SYNC); r != CUDA_SUCCESS) {
    return refuse(RefusalCode::VendorCallFailed,
                  std::format("cuDevicePrimaryCtxSetFlags : erreur {}", static_cast<int>(r)));
  }
  return {};
}

DeviceUuid uuid_of(const cudaDeviceProp& properties) {
  DeviceUuid uuid{};
  for (std::size_t i = 0; i < uuid.size(); ++i) uuid[i] = static_cast<std::uint8_t>(properties.uuid.bytes[i]);
  return uuid;
}

// Tenseur alloué dans le pool de l'appareil, rendu à sa destruction : en file derrière toutes les voies
// tant que le backend vit (sans synchroniser l'appareil), par cudaFree ensuite.
class CudaTensorBuffer final : public TensorBuffer {
 public:
  CudaTensorBuffer(int device, void* memory, Tensor tensor,
                   std::weak_ptr<CudaBackend::TensorReleaser> releaser)
      : device_(device), memory_(memory), tensor_(tensor), releaser_(std::move(releaser)) {}
  ~CudaTensorBuffer() override {
    cuda_warn(cudaSetDevice(device_), "cudaSetDevice");
    if (const auto owner = releaser_.lock(); owner && owner->backend != nullptr) {
      owner->backend->free_after_lanes(memory_);
      return;
    }
    cudaFree(memory_);
  }
  CudaTensorBuffer(const CudaTensorBuffer&) = delete;
  CudaTensorBuffer& operator=(const CudaTensorBuffer&) = delete;
  const Tensor& tensor() const override { return tensor_; }

 private:
  int device_;
  void* memory_;
  Tensor tensor_;
  std::weak_ptr<CudaBackend::TensorReleaser> releaser_;
};

}  // namespace

std::expected<void, Refusal> CudaBackend::create_events() {
  for (Held& held : held_) {
    if (auto ok = cuda_check(cudaEventCreateWithFlags(&held.done, cudaEventDisableTiming), "cudaEventCreate");
        !ok)
      return std::unexpected(ok.error());
  }
  if (auto ok =
          cuda_check(cudaEventCreateWithFlags(&retired_done_, cudaEventDisableTiming), "cudaEventCreate");
      !ok)
    return std::unexpected(ok.error());
  for (cudaEvent_t& fence : fences_) {
    if (auto ok = cuda_check(cudaEventCreateWithFlags(&fence, cudaEventDisableTiming), "cudaEventCreate");
        !ok)
      return std::unexpected(ok.error());
  }
  return {};
}

std::expected<std::unique_ptr<CudaBackend>, Refusal> CudaBackend::create(const BackendInit& init) {
  std::unique_ptr<CudaBackend> backend(new CudaBackend());
  backend->log_ = init.log;
  backend->cache_dir_ = init.cache_dir;
  backend->packed_warp_ = (init.trials & kTrialPackedWarp) != 0;
  backend->pose_field_on_ = (init.trials & kTrialPoseField) != 0;
  backend->rife_cuda_direct_ = (init.trials & kRifeCudaDirect) != 0;
  backend->gmfss_feature_reuse_ = (init.trials & kTrialGmfssFeatureReuse) != 0;
  backend->gmfss_direct_splats_ = (init.trials & kTrialGmfssDirectSplats) != 0;
  backend->sharp1_winograd_ = (init.trials & kDisableSharp1Winograd) == 0;
  backend->gmfss_folded_tail_ = (init.trials & kDisableGmfssFoldedTail) == 0;
  backend->span_fp8_native_blocks_ = (init.trials & kTrialSpanFp8NativeBlocks) != 0;
  backend->interpolate_first_ = (init.trials & kTrialInterpolateFirst) != 0;
  backend->tfix_tile48_ = (init.trials & kTrialTfixTile48) != 0;
  backend->tfix_conf_fused_ = (init.trials & kTrialTfixConfFused) != 0;
  backend->span_l2_discard_ = (init.trials & kTrialSpanL2Discard) != 0;
  // Deux essais de banc, sans bit de BackendInit::trials (trial_options.h, kTrialEnv).
  const char* const ordered = std::getenv("KIRARI_AB_ORDERED_REDUCTIONS");  // env: banc
  const char* const pan_once = std::getenv("KIRARI_AB_WARP_PAN_ONCE");      // env: banc
  backend->ordered_reductions_ = ordered != nullptr && std::string_view(ordered) == "1";
  backend->warp_pan_once_ = pan_once != nullptr && std::string_view(pan_once) == "1";
  int count = 0;
  if (auto ok = cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount"); !ok) {
    // C31-04 : le pilote trop ancien et l'absence de carte gardent leur code ; le reste dit un composant
    // absent.
    const RefusalCode code =
        ok.error().code == RefusalCode::SdkRejected || ok.error().code == RefusalCode::DeviceUnavailable
            ? ok.error().code
            : RefusalCode::LibraryUnavailable;
    return refuse(code, ok.error().detail);
  }
  // L'appareil du rendu, par UUID ; sans rendu (outils, tests), le premier.
  std::optional<int> chosen;
  for (int i = 0; i < count && !chosen; ++i) {
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, i) != cudaSuccess) continue;
    if (init.render == nullptr || uuid_of(properties) == init.render->uuid) {
      chosen = i;
      backend->properties_ = properties;
    }
  }
  if (!chosen) {
    return refuse(RefusalCode::DeviceMismatch, "aucun appareil CUDA n'a l'UUID de l'appareil de rendu");
  }
  backend->device_ = *chosen;
  // Nos noyaux CUDA natifs demandent les cœurs Tensor : à partir des RTX 20 (sm 7.5). Les GTX 16, en sm 7.5
  // sans cœurs Tensor, et les cartes plus anciennes passent par le backend Vulkan, que le lecteur charge
  // après ce refus (backend_library.cpp).
  const cudaDeviceProp& card = backend->properties_;
  const bool gtx16 = std::string_view(card.name).find("GTX 16") != std::string_view::npos;
  if (card.major * 10 + card.minor < 75 || gtx16)
    return refuse(RefusalCode::FeatureUnavailable,
                  std::format("{} (sm {}.{}) : sans cœurs Tensor, cette carte passe par Vulkan", card.name,
                              card.major, card.minor));
  backend->uuid_ = uuid_of(backend->properties_);
  if (auto ok = share_primary_context(backend->device_); !ok) return std::unexpected(ok.error());
  if (auto ok = backend->bind(); !ok) return std::unexpected(ok.error());
  cuda_warn(cudaRuntimeGetVersion(&backend->runtime_version_), "cudaRuntimeGetVersion");
  cuda_warn(cudaDriverGetVersion(&backend->driver_version_), "cudaDriverGetVersion");
  if (auto ok = backend->create_lanes(); !ok) return std::unexpected(ok.error());
  if (auto ok = backend->create_events(); !ok) return std::unexpected(ok.error());
  const GpuTiming::Report report = [log = init.log](std::string_view text) {
    if (log) log(BackendLogLevel::Info, text);
  };
  backend->role_timing_ = {std::make_unique<GpuTiming>("agrandissement", report),
                           std::make_unique<GpuTiming>("interpolation", report),
                           std::make_unique<GpuTiming>("mesure", nullptr)};
  backend->span_parts_ = {std::make_unique<GpuTiming>("SPAN, corps", nullptr),
                          std::make_unique<GpuTiming>("SPAN, attente de l'emplacement de l'anneau", nullptr),
                          std::make_unique<GpuTiming>("SPAN, queue (to_pixel, anneau)", nullptr)};
  backend->chain_span_ = std::make_unique<GpuSpan>("source jusqu'à son SPAN");
  backend->log(BackendLogLevel::Info,
               std::format("CUDA {}.{} sur {} (sm {}.{}), {} voie{} de calcul",
                           backend->runtime_version_ / 1000, backend->runtime_version_ % 1000 / 10,
                           backend->properties_.name, backend->properties_.major, backend->properties_.minor,
                           backend->lanes_, backend->lanes_ > 1 ? "s" : ""));
#ifdef _WIN32
  backend->log(BackendLogLevel::Info, hags_state());
#endif
  return backend;
}

namespace {

// Les lectures vers l'hôte d'un anneau (pair_reads_, flow_reads_, stats_reads_) : mémoire d'appareil, mémoire
// hôte épinglée et événement, chacun s'il a été créé.
template <typename Reads>
void free_reads(const Reads& reads) {
  for (const auto& read : reads) {
    if (read.device != nullptr) cudaFree(read.device);
    if (read.host != nullptr) cudaFreeHost(read.host);
    if (read.done != nullptr) cudaEventDestroy(read.done);
  }
}

}  // namespace

CudaBackend::~CudaBackend() {
  releaser_->backend = nullptr;  // un tenseur détruit après le backend se libère par cudaFree
  // Rien de créé : create_lanes a échoué avant la première file. Une file créée suffit à tout passer en
  // revue (événements et files déjà créés d'une création interrompue au milieu) ; stream_ n'est posé qu'à
  // la fin de create_lanes.
  if (!any_lane()) return;
  cudaSetDevice(device_);
  // Un noyau en vol peut encore lire ce qui va être libéré : les files se vident d'abord.
  for (cudaStream_t lane : streams_) {
    if (lane != nullptr) cudaStreamSynchronize(lane);
  }
  log_profile();
  stages_.clear();
  slots_.clear();
  for (auto& timing : role_timing_) timing.reset();
  for (auto& timing : span_parts_) timing.reset();
  chain_span_.reset();
  if (retired_done_ != nullptr) cudaEventDestroy(retired_done_);
  free_reads(pair_reads_);
  for (const PairRead& read : pair_reads_) {
    if (read.blocks_device != nullptr) cudaFree(read.blocks_device);
    if (read.blocks_host != nullptr) cudaFreeHost(read.blocks_host);
    if (read.partials_device != nullptr) cudaFree(read.partials_device);
  }
  free_reads(flow_reads_);
  free_reads(stats_reads_);
  for (void* scratch : {static_cast<void*>(ingest_rows_), static_cast<void*>(splat_sums_), grid_motion_,
                        static_cast<void*>(pan_estimate_), static_cast<void*>(pose_field_), deband_out_}) {
    if (scratch != nullptr) cudaFree(scratch);
  }
  uploads_.reset();  // attend ses envois et les ingestions qui les lisent
  release_yuv_tables();
  release_chroma_tables();
  for (const MappedFences& block : mapped_fences_) cudaHostUnregister(block.host);  // pas rendus par l'étage
  mapped_fences_.clear();
  for (Held& held : held_) {
    held.data.reset();
    if (held.done != nullptr) cudaEventDestroy(held.done);
  }
  for (cudaEvent_t fence : fences_) {
    if (fence != nullptr) cudaEventDestroy(fence);
  }
  release_arenas();  // avant la purge du pool (B33-01)
  destroy_lanes();   // et rend la réserve CUDA au pilote
}

// Le profil GPU de la séance au journal, à la destruction (--one-lane pour le coût propre de chaque moteur).
void CudaBackend::log_profile() noexcept try {
  if (const int used = std::popcount(used_lanes_); used > 1 && !stages_.empty()) {
    log(BackendLogLevel::Info,
        std::format("profil GPU · {} voies en parallèle : chaque temps court sur la file de son étape, "
                    "recouvrement avec les autres voies compris (--one-lane : coût propre de chaque moteur)",
                    used));
  }
  for (auto& [name, timing] : stages_) {
    if (const std::string line = timing->summary(); !line.empty())
      log(BackendLogLevel::Info, "profil GPU · " + line);
  }
  for (const auto& timing : role_timing_) {
    if (const std::string line = timing ? timing->summary() : std::string(); !line.empty())
      log(BackendLogLevel::Info, "profil GPU · rôle " + line);
  }
  for (const auto& timing : span_parts_) {
    if (const std::string line = timing ? timing->summary() : std::string(); !line.empty())
      log(BackendLogLevel::Info, "profil GPU · " + line);
  }
  if (chain_span_) {
    if (const std::string line = chain_span_->summary(); !line.empty())
      log(BackendLogLevel::Info, "profil GPU · " + line);
  }
} catch (...) {  // NOLINT(bugprone-empty-catch) : le journal du profil est facultatif à la fermeture
}

std::expected<void, Refusal> CudaBackend::bind() const {
  return cuda_check(cudaSetDevice(device_), "cudaSetDevice");
}

void CudaBackend::log(BackendLogLevel level, std::string_view message) const {
  if (log_) log_(level, message);
}

BackendCaps CudaBackend::capabilities() const {
  return BackendCaps{
      .name = "cuda",
      .device_name = properties_.name,
      .driver_version = std::format("CUDA {}.{}", driver_version_ / 1000, driver_version_ % 1000 / 10),
      .needs_host_sync = false,
      .fp16 = true,
      .span_fp8_cutlass = SpanFp8Net::supported_device(properties_.major, properties_.minor),
      .span_fp16_cutlass = SpanFp8Net::supported_fp16_device(properties_.major, properties_.minor),
      .gpu_arch = std::format("sm_{}{}", properties_.major, properties_.minor),
      .span_fp8_kernels = SpanFp8Net::kKernelsVersion,
      .rife_fused = true,
      .drba_fused = true,
      .gmfss = true,
      .matrix_units = true,
      .lanes = lanes_,
      .ring_targets = true,
      .ring_rgb10a2 = true,
      .yuv_targets = true};
}

DeviceMatch CudaBackend::match(const DeviceUuid& render_device) const {
  return render_device == uuid_ ? DeviceMatch::Same : DeviceMatch::Different;
}

// Les modèles que les noyaux natifs savent prendre : paquets (SPAN, ArtCNN) et manifestes des réseaux coupés
// en morceaux ; rien pour un ONNX ordinaire.
std::optional<std::expected<Artifact, Refusal>> CudaBackend::build_special(const ModelSpec& model,
                                                                           const ShapeSet& shapes,
                                                                           Progress& progress) {
  // Une variante du SPAN en paquet de poids : les noyaux CUTLASS la lisent telle quelle.
  if (is_span_fp8_package(model.onnx_path)) return build_span_fp8(model, shapes);
  if (is_artcnn_native(model.onnx_path)) return build_artcnn(model, shapes);
  // RIFE coupé en six morceaux : six constructions, un seul artefact.
  if (onnx::is_rife_fused_manifest(model.onnx_path)) return build_rife_fused(model, shapes, progress);
  // DistilDRBA coupé en quatre morceaux : quatre constructions, un seul artefact.
  if (onnx::is_drba_fused_manifest(model.onnx_path)) return build_drba_fused(model, shapes, progress);
  // TemporalFix coupé en morceaux : l'encodeur ou la fenêtre.
  if (onnx::is_tfix_fused_manifest(model.onnx_path)) return build_tfix_fused(model, shapes, progress);
  // La fusion de GMFSS coupée pour le GridNet natif : la fusion entière et son IFNet.
  if (onnx::is_gmfss_fused_manifest(model.onnx_path)) return build_gmfss_fused(model, shapes, progress);
  // La paire de GMFSS coupée pour le FeatureNet et le MetricNet natifs : la paire entière et son flot.
  if (onnx::is_gmfss_pair_manifest(model.onnx_path)) return build_gmfss_pair(model, shapes, progress);
  return std::nullopt;
}

std::expected<Artifact, Refusal> CudaBackend::build(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress) {
  if (auto special = build_special(model, shapes, progress)) return std::move(*special);
  // Un ONNX ordinaire n'a pas de noyaux natifs ici : le lecteur le passe à Vulkan (ADR 0018).
  return refuse(RefusalCode::FeatureUnavailable, std::format("{} : pas de noyaux CUDA natifs pour ce modèle",
                                                             core::to_utf8(model.onnx_path.filename())));
}

std::expected<std::unique_ptr<Engine>, Refusal> CudaBackend::load(const Artifact& artifact) {
  if (auto ok = bind(); !ok) return std::unexpected(ok.error());
  if (span_fp8_artifact_shape(artifact.cache_key)) return load_span_fp8(artifact);
  if (artcnn_artifact_shape(artifact.cache_key)) return load_artcnn(artifact);
  if (artifact.cache_key.starts_with(kRifeCudaArtifact)) return load_rife_cuda(artifact);
  if (drba_fused_artifact_key_parse(artifact.cache_key)) return load_drba_fused(artifact);
  if (tfix_fused_artifact_key_parse(artifact.cache_key)) return load_tfix_fused(artifact);
  if (gmfss_fused_artifact_key_parse(artifact.cache_key)) return load_gmfss_fused(artifact);
  if (gmfss_pair_artifact_key_parse(artifact.cache_key)) return load_gmfss_pair(artifact);
  return refuse(RefusalCode::ModelMismatch, "artefact inconnu du backend CUDA : " + artifact.cache_key);
}

std::expected<std::unique_ptr<TensorBuffer>, Refusal> CudaBackend::alloc_tensor(TensorType type,
                                                                                const Shape& shape) {
  if (type != TensorType::F16 && type != TensorType::F32) {
    return refuse(RefusalCode::FormatUnsupported, "tenseur : F16 ou F32 seulement");
  }
  // La borne commune à Vulkan (gpu/tensor.h, P2.28).
  const auto bytes = static_cast<std::size_t>(dense_tensor_bytes(type, shape));
  if (bytes == 0)
    return refuse(RefusalCode::ShapeInvalid,
                  "tenseur : dimension hors de [1, 2^24] ou plus de 2^32 éléments");
  if (auto ok = bind(); !ok) return std::unexpected(ok.error());
  void* memory = nullptr;
  // Dans le pool, sur la file courante, puis cette file attendue : le tenseur est aussitôt valable pour
  // toutes les voies. Une allocation se fait à la préparation, rarement pendant la lecture.
  if (auto ok = cuda_check(cudaMallocAsync(&memory, bytes, stream_), "cudaMallocAsync"); !ok)
    return std::unexpected(ok.error());
  if (auto ok = cuda_check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize"); !ok) {
    cudaFree(memory);
    return std::unexpected(ok.error());
  }
  const Tensor tensor{.type = type, .shape = shape, .handle = reinterpret_cast<std::uintptr_t>(memory)};
  return std::make_unique<CudaTensorBuffer>(device_, memory, tensor, releaser_);
}

void CudaBackend::free_after_lanes(void* memory) {
  if (memory == nullptr) return;
  const auto handle = reinterpret_cast<std::uintptr_t>(memory);
  invalidate_warp_pack(std::span(&handle, 1));
  hazards_.forget(handle);  // libérée derrière toutes les voies (A21-09)
  // Une allocation future à la même adresse n'hérite pas du drapeau compact de RIFE (B03-04).
  forget_rife_input(reinterpret_cast<std::uintptr_t>(memory));
  cudaStream_t free_on = stream_;
  bool ordered = free_on != nullptr;
  for (std::size_t lane = 0; lane < kLanes && ordered; ++lane) {
    const cudaStream_t other = streams_[lane];
    if (other == nullptr || other == free_on) continue;
    // Un événement par voie, créé une fois : l'attente posée garde l'état qu'il avait à cet instant, le
    // réenregistrer ensuite ne la change pas.
    cudaEvent_t& mark = free_marks_[lane];
    if (mark == nullptr && cudaEventCreateWithFlags(&mark, cudaEventDisableTiming) != cudaSuccess)
      mark = nullptr;
    ordered = mark != nullptr && cudaEventRecord(mark, other) == cudaSuccess &&
              cudaStreamWaitEvent(free_on, mark, 0) == cudaSuccess;
  }
  if (ordered && cudaFreeAsync(memory, free_on) == cudaSuccess) return;
  static_cast<void>(clear_error());
  cuda_warn(cudaFree(memory), "cudaFree");  // repli : la libération synchrone d'avant
}

void CudaBackend::tune_pool() const {
  cudaMemPool_t pool = nullptr;
  if (cudaDeviceGetDefaultMemPool(&pool, device_) != cudaSuccess) {
    static_cast<void>(clear_error());
    return;
  }
  std::uint64_t keep = UINT64_MAX;
  int internal = 0;
  if (cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep) != cudaSuccess ||
      cudaMemPoolSetAttribute(pool, cudaMemPoolReuseAllowInternalDependencies, &internal) != cudaSuccess)
    static_cast<void>(clear_error());
}

std::string shape_text(const ShapeSet& shapes) {
  const auto one = [](const Shape& shape) {
    return std::format("{}×{}×{}×{}", shape.dims[0], shape.dims[1], shape.dims[2], shape.dims[3]);
  };
  if (shapes.min == shapes.opt && shapes.opt == shapes.max) return one(shapes.opt);
  return std::format("min {}, opt {}, max {}", one(shapes.min), one(shapes.opt), one(shapes.max));
}

std::expected<void, Refusal> CudaBackend::order_engine(const void* engine, std::span<const Tensor> inputs,
                                                       std::span<const Tensor> outputs, bool restores) {
  order_reads_.clear();
  order_writes_.clear();
  order_writes_.push_back(reinterpret_cast<std::uintptr_t>(arena().get()));
  order_writes_.push_back(reinterpret_cast<std::uintptr_t>(engine));
  for (const Tensor& tensor : inputs) {
    order_reads_.push_back(tensor.handle);
    // restore_rife_times réécrira le plan de l'instant de cette entrée sur la voie courante : une écriture,
    // que les lectures encore en vol sur une autre voie précèdent, et que les suivantes attendront (C01-02).
    const std::uintptr_t key = tensor.handle + tensor.offset;
    if (restores && std::ranges::find(stale_times_, key, &StaleTime::key) != stale_times_.end())
      order_writes_.push_back(tensor.handle);
  }
  for (const Tensor& tensor : outputs) order_writes_.push_back(tensor.handle);
  return order(order_reads_, order_writes_);
}

GpuTiming& CudaBackend::stage(std::string_view name) {
  push_launches();
  auto found = stages_.find(name);
  if (found == stages_.end())
    found = stages_.emplace(std::string(name), std::make_unique<GpuTiming>(std::string(name), nullptr)).first;
  return *found->second;
}

std::expected<void, Refusal> CudaBackend::enqueue(Engine& engine, std::span<const Tensor> inputs,
                                                  std::span<Tensor> outputs) {
  // Étape 5.2 : qui lit l'entrée de RIFE en dernier décide de ce que rife_time y écrit. Chaque entrée : la
  // deuxième de DistilDRBA (pair12) efface aussi un drapeau posé sur son adresse (B03-04).
  const bool fused_rife = dynamic_cast<RifeFusedEngine*>(&engine) != nullptr;
  for (const Tensor& input : inputs) note_rife_reader(input, fused_rife);
  if (auto* rife = dynamic_cast<RifeFusedEngine*>(&engine)) return enqueue_rife_fused(*rife, inputs, outputs);
  if (auto* drba = dynamic_cast<DrbaFusedEngine*>(&engine)) return enqueue_drba_fused(*drba, inputs, outputs);
  if (dynamic_cast<TfixWindowEngine*>(&engine) != nullptr ||
      dynamic_cast<TfixEncoderEngine*>(&engine) != nullptr)
    return enqueue_tfix_fused(engine, inputs, outputs);
  if (auto* gmfss = dynamic_cast<GmfssFusedEngine*>(&engine))
    return enqueue_gmfss_fused(*gmfss, inputs, outputs);
  if (auto* pair = dynamic_cast<GmfssPairEngine*>(&engine)) return enqueue_gmfss_pair(*pair, inputs, outputs);
  if (auto* artcnn = dynamic_cast<ArtcnnEngine*>(&engine)) return enqueue_artcnn(*artcnn, inputs, outputs);
  auto* span = dynamic_cast<SpanFp8Engine*>(&engine);
  if (span == nullptr) return refuse(RefusalCode::DeviceMismatch, "enqueue : moteur d'un autre backend");
  return enqueue_span_fp8(*span, inputs, outputs);
}

std::expected<Fence, Refusal> CudaBackend::signal() {
  cudaEvent_t event = fences_[fence_count_ % kFences];
  ++fence_count_;
  // La barrière suit le travail de toutes les voies.
  if (auto ok = bind().and_then([&] { return join(); }).and_then([&] {
        return cuda_check(cudaEventRecord(event, stream_), "cudaEventRecord");
      });
      !ok) {
    return std::unexpected(std::move(ok.error()));
  }
  return Fence{.handle = reinterpret_cast<std::uintptr_t>(event), .value = fence_count_};
}

std::expected<void, Refusal> CudaBackend::wait(const Fence& fence) {
  auto* event = reinterpret_cast<cudaEvent_t>(fence.handle);  // NOLINT(performance-no-int-to-ptr)
  if (auto ok = bind(); !ok) return ok;
  // Toutes les voies attendent : le travail enfilé après, sur n'importe laquelle, suit la barrière.
  for (std::size_t lane = 0; lane < static_cast<std::size_t>(lanes_); ++lane) {
    const cudaStream_t stream = lanes_ > 1 ? streams_[lane] : stream_;
    if (auto ok = cuda_check(cudaStreamWaitEvent(stream, event, 0), "cudaStreamWaitEvent"); !ok) return ok;
  }
  return {};
}

}  // namespace kirari::gpu::cuda

namespace kirari::gpu::cuda {

std::vector<GpuStageSummary> CudaBackend::gpu_profile() {
  std::vector<GpuStageSummary> out;
  out.reserve(stages_.size() + role_timing_.size());
  for (auto& [name, timing] : stages_) out.push_back(timing->profile());
  for (const auto& timing : role_timing_) {
    if (!timing) continue;
    GpuStageSummary s = timing->profile();
    s.name = "rôle " + s.name;
    out.push_back(std::move(s));
  }
  if (chain_span_) out.push_back(chain_span_->profile());
  std::erase_if(out, [](const GpuStageSummary& s) { return s.count == 0; });
  return out;
}

void CudaBackend::push_launches() {
#ifdef _WIN32
  // WDDM garde les lancements dans un lot logiciel jusqu'au prochain appel qui force l'envoi : chaque
  // passage d'une étape à la suivante pousse le lot, pas seulement la fin de l'image. L'état « pas
  // prêt » est la réponse normale ; une vraie erreur reparaîtra au prochain appel CUDA.
  if (stream_ != nullptr) static_cast<void>(cudaStreamQuery(stream_));
#endif
}

}  // namespace kirari::gpu::cuda
