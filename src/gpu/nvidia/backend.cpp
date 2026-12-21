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
#include "gpu/nvidia/card_rules.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/cuda_warn.h"
#include "gpu/nvidia/nets/artcnn/engine.h"
#include "gpu/nvidia/nets/drba/engine.h"
#include "gpu/nvidia/nets/gmfss/engine.h"
#include "gpu/nvidia/nets/image_key.h"
#include "gpu/nvidia/nets/rife/engine.h"
#include "gpu/nvidia/nets/span/engine.h"
#include "gpu/nvidia/nets/tfix/tfix_fused_engine.h"
#include "gpu/nvidia/nets/tfix/tfix_plan.h"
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
// Hardware-accelerated GPU scheduling (HAGS): HwSchMode 2 in the registry. Without it, WDDM keeps the
// launches in a software batch that only a stream query pushes (push_launches).
std::string hags_state() {
  DWORD mode = 0;
  DWORD size = sizeof(mode);
  const LSTATUS status =
      RegGetValueW(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers", L"HwSchMode",
                   RRF_RT_REG_DWORD, nullptr, &mode, &size);
  // Without a HwSchMode value, Windows follows its default (on under Windows 11 for a card that supports it):
  // nobody touched the setting. The player forces the submission at each stage in every case (push_launches):
  // the state only serves the log.
  if (status == ERROR_FILE_NOT_FOUND)
    return "hardware-accelerated GPU scheduling (HAGS): system default (HwSchMode missing)";
  if (status != ERROR_SUCCESS) return "hardware-accelerated GPU scheduling (HAGS): state unreadable";
  return mode == 2 ? "hardware-accelerated GPU scheduling (HAGS): on"
                   : "hardware-accelerated GPU scheduling (HAGS): off, WDDM submission forced at each step";
}
#endif
}  // namespace

namespace {

// The primary context is shared with NVDEC (FFmpeg, AV_CUDA_USE_PRIMARY_CONTEXT), which wants it in blocking
// wait mode (CU_CTX_SCHED_BLOCKING_SYNC) and refuses a context already active with other flags. The runtime
// activates it with its own (cudaInitDevice ignores this flag): we set them through the driver API before any
// activation.
std::expected<void, Refusal> share_primary_context(int ordinal) {
  if (const CUresult r = cuInit(0); r != CUDA_SUCCESS) {
    return refuse(RefusalCode::LibraryUnavailable, std::format("cuInit: error {}", static_cast<int>(r)));
  }
  CUdevice device = 0;
  unsigned flags = 0;
  int active = 0;
  if (cuDeviceGet(&device, ordinal) != CUDA_SUCCESS ||
      cuDevicePrimaryCtxGetState(device, &flags, &active) != CUDA_SUCCESS) {
    return refuse(RefusalCode::VendorCallFailed, "cuDevicePrimaryCtxGetState");
  }
  // The scheduling mode alone: another bit (host map, local memory) does not bother NVDEC.
  constexpr unsigned kSchedMask = 0x7;
  if ((flags & kSchedMask) == CU_CTX_SCHED_BLOCKING_SYNC) return {};
  if (active != 0) {
    return refuse(
        RefusalCode::DeviceMismatch,
        std::format("primary CUDA context already active with flags {:#x}: NVDEC would refuse it", flags));
  }
  if (const CUresult r = cuDevicePrimaryCtxSetFlags(device, CU_CTX_SCHED_BLOCKING_SYNC); r != CUDA_SUCCESS) {
    return refuse(RefusalCode::VendorCallFailed,
                  std::format("cuDevicePrimaryCtxSetFlags: error {}", static_cast<int>(r)));
  }
  return {};
}

DeviceUuid uuid_of(const cudaDeviceProp& properties) {
  DeviceUuid uuid{};
  for (std::size_t i = 0; i < uuid.size(); ++i) uuid[i] = static_cast<std::uint8_t>(properties.uuid.bytes[i]);
  return uuid;
}

// Tensor allocated in the device pool, returned at its destruction: queued behind all lanes as long as the
// backend lives (without synchronizing the device), through cudaFree afterwards.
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
  backend->gmfss_feature_reuse_ = (init.trials & kTrialGmfssFeatureReuse) != 0;
  backend->gmfss_direct_splats_ = (init.trials & kTrialGmfssDirectSplats) != 0;
  backend->sharp1_winograd_ = (init.trials & kDisableSharp1Winograd) == 0;
  // Fast GMFlow (f16 sums at the quarter, reference card only: tuned_card): −10 % on the pair for 69.6 dB
  // against the f32 sums, RTX 4070 Ti. A precision given up for speed, so "Speed over precision" unchecked
  // turns it off.
  backend->strict_precision_ = (init.trials & kStrictPrecision) != 0;
  backend->gmflow_fast_ = !backend->strict_precision_;
  // Three bench trials, without a bit of BackendInit::trials (trial_options.h, kTrialEnv).
  const char* const ordered = std::getenv("KIRARI_AB_ORDERED_REDUCTIONS");  // env: bench
  const char* const pan_once = std::getenv("KIRARI_AB_WARP_PAN_ONCE");      // env: bench
  const char* const tfix_sums = std::getenv("KIRARI_AB_TFIX_SUMS");         // env: bench
  backend->ordered_reductions_ = ordered != nullptr && std::string_view(ordered) == "1";
  backend->warp_pan_once_ = pan_once != nullptr && std::string_view(pan_once) == "1";
  if (tfix_sums != nullptr) backend->tfix_sums_ = tfix_plan::sums_named(tfix_sums);
  int count = 0;
  if (auto ok = cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount"); !ok) {
    // A driver that is too old and a missing card keep their code; the rest reports a missing component.
    const RefusalCode code =
        ok.error().code == RefusalCode::SdkRejected || ok.error().code == RefusalCode::DeviceUnavailable
            ? ok.error().code
            : RefusalCode::LibraryUnavailable;
    return refuse(code, ok.error().detail);
  }
  // The render device, by UUID; without render (tools, tests), the first one.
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
    return refuse(RefusalCode::DeviceMismatch, "no CUDA device has the render device UUID");
  }
  backend->device_ = *chosen;
  // Our native CUDA kernels require Tensor Cores (card_rules.h): the cards without them go through the Vulkan
  // backend, which the player loads after this refusal (backend_library.cpp).
  const cudaDeviceProp& card = backend->properties_;
  if (!tensor_cores(card.name, card.major, card.minor))
    return refuse(RefusalCode::FeatureUnavailable,
                  std::format("{} (sm {}.{}): without Tensor cores, this card goes through Vulkan", card.name,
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
  backend->role_timing_ = {std::make_unique<GpuTiming>("upscale", report),
                           std::make_unique<GpuTiming>("interpolation", report),
                           std::make_unique<GpuTiming>("measurement", nullptr)};
  backend->span_parts_ = {std::make_unique<GpuTiming>("SPAN, body", nullptr),
                          std::make_unique<GpuTiming>("SPAN, waiting for the ring slot", nullptr),
                          std::make_unique<GpuTiming>("SPAN, tail (to_pixel, ring)", nullptr)};
  backend->chain_span_ = std::make_unique<GpuSpan>("source up to its SPAN");
  backend->log(BackendLogLevel::Info,
               std::format("CUDA {}.{} on {} (sm {}.{}), {} compute lane{}", backend->runtime_version_ / 1000,
                           backend->runtime_version_ % 1000 / 10, backend->properties_.name,
                           backend->properties_.major, backend->properties_.minor, backend->lanes_,
                           backend->lanes_ > 1 ? "s" : ""));
#ifdef _WIN32
  backend->log(BackendLogLevel::Info, hags_state());
#endif
  return backend;
}

namespace {

// The host readbacks of a ring (pair_reads_, flow_reads_, stats_reads_): device memory, pinned host memory
// and event, each if it was created.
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
  releaser_->backend = nullptr;  // a tensor destroyed after the backend is freed through cudaFree
  // Nothing created: create_lanes failed before the first stream. One created stream is enough to go through
  // everything (events and streams already created by a creation interrupted midway); stream_ is only set at
  // the end of create_lanes.
  if (!any_lane()) return;
  cudaSetDevice(device_);
  // A kernel in flight may still read what is about to be freed: the streams are drained first.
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
  for (void* scratch : {static_cast<void*>(ingest_rows_), static_cast<void*>(splat_sums_),
                        static_cast<void*>(pan_estimate_), static_cast<void*>(pose_field_), deband_out_}) {
    if (scratch != nullptr) cudaFree(scratch);
  }
  uploads_.reset();  // waits for its uploads and the ingestions that read them
  release_yuv_tables();
  release_chroma_tables();
  for (const MappedFences& block : mapped_fences_)
    cudaHostUnregister(block.host);  // not returned by the stage
  mapped_fences_.clear();
  for (Held& held : held_) {
    held.data.reset();
    if (held.done != nullptr) cudaEventDestroy(held.done);
  }
  for (cudaEvent_t fence : fences_) {
    if (fence != nullptr) cudaEventDestroy(fence);
  }
  release_arenas();  // before purging the pool
  destroy_lanes();   // and returns the CUDA reserve to the driver
}

// The session's GPU profile in the log, at destruction (--one-lane for each engine's own cost).
void CudaBackend::log_profile() noexcept try {
  if (const int used = std::popcount(used_lanes_); used > 1 && !stages_.empty()) {
    log(BackendLogLevel::Info,
        std::format("GPU profile · {} lanes in parallel: each time runs on its step's queue, "
                    "overlap with the other lanes included (--one-lane: each engine's own cost)",
                    used));
  }
  for (auto& [name, timing] : stages_) {
    if (const std::string line = timing->summary(); !line.empty())
      log(BackendLogLevel::Info, "GPU profile · " + line);
  }
  for (const auto& timing : role_timing_) {
    if (const std::string line = timing ? timing->summary() : std::string(); !line.empty())
      log(BackendLogLevel::Info, "GPU profile · role " + line);
  }
  for (const auto& timing : span_parts_) {
    if (const std::string line = timing ? timing->summary() : std::string(); !line.empty())
      log(BackendLogLevel::Info, "GPU profile · " + line);
  }
  if (chain_span_) {
    if (const std::string line = chain_span_->summary(); !line.empty())
      log(BackendLogLevel::Info, "GPU profile · " + line);
  }
} catch (...) {  // NOLINT(bugprone-empty-catch): the profile log is optional at closing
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
      .fp16 = true,
      .span_fp16_cutlass = SpanFp8Net::supported_fp16_device(properties_.major, properties_.minor),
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

// The models that the native kernels can take: packages (SPAN, ArtCNN) and manifests of networks split into
// pieces; nothing for an ordinary ONNX.
std::optional<std::expected<Artifact, Refusal>> CudaBackend::build_special(const ModelSpec& model,
                                                                           const ShapeSet& shapes,
                                                                           Progress& progress) {
  // A SPAN variant as a weight package: the native kernels read it as is.
  if (is_span_fp8_package(model.onnx_path)) return build_span_fp8(model, shapes);
  if (is_artcnn_native(model.onnx_path)) return build_artcnn(model, shapes);
  // RIFE split into six pieces: six builds, a single artifact.
  if (onnx::is_rife_fused_manifest(model.onnx_path)) return build_rife_fused(model, shapes, progress);
  // DistilDRBA split into four pieces: four builds, a single artifact.
  if (onnx::is_drba_fused_manifest(model.onnx_path)) return build_drba_fused(model, shapes, progress);
  // TemporalFix split into pieces: the encoder or the window.
  if (onnx::is_tfix_fused_manifest(model.onnx_path)) return build_tfix_fused(model, shapes, progress);
  // GMFSS's fusion split for the native GridNet: the whole fusion and its IFNet.
  if (onnx::is_gmfss_fused_manifest(model.onnx_path)) return build_gmfss_fused(model, shapes, progress);
  // GMFSS's pair split for the native FeatureNet and MetricNet: the whole pair and its flow.
  if (onnx::is_gmfss_pair_manifest(model.onnx_path)) return build_gmfss_pair(model, shapes, progress);
  return std::nullopt;
}

std::expected<Artifact, Refusal> CudaBackend::build(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress) {
  if (auto special = build_special(model, shapes, progress)) return std::move(*special);
  // An ordinary ONNX has no native kernels here: the player hands it to Vulkan.
  return refuse(RefusalCode::FeatureUnavailable, std::format("{}: no native CUDA kernels for this model",
                                                             core::to_utf8(model.onnx_path.filename())));
}

std::expected<std::unique_ptr<Engine>, Refusal> CudaBackend::load(const Artifact& artifact) {
  if (auto ok = bind(); !ok) return std::unexpected(ok.error());
  if (parse_image_key(kSpanKeyPrefix, artifact.cache_key)) return load_span_fp8(artifact);
  if (parse_image_key(kArtcnnKeyPrefix, artifact.cache_key)) return load_artcnn(artifact);
  if (artifact.cache_key.starts_with(kRifeCudaArtifact)) return load_rife_cuda(artifact);
  if (drba_fused_artifact_key_parse(artifact.cache_key)) return load_drba_fused(artifact);
  if (tfix_fused_artifact_key_parse(artifact.cache_key)) return load_tfix_fused(artifact);
  if (gmfss_fused_artifact_key_parse(artifact.cache_key)) return load_gmfss_fused(artifact);
  if (gmfss_pair_artifact_key_parse(artifact.cache_key)) return load_gmfss_pair(artifact);
  return refuse(RefusalCode::ModelMismatch, "artifact unknown to the CUDA backend: " + artifact.cache_key);
}

std::expected<std::unique_ptr<TensorBuffer>, Refusal> CudaBackend::alloc_tensor(TensorType type,
                                                                                const Shape& shape) {
  if (type != TensorType::F16 && type != TensorType::F32) {
    return refuse(RefusalCode::FormatUnsupported, "tensor: F16 or F32 only");
  }
  // The bound shared with Vulkan (gpu/tensor.h).
  const auto bytes = static_cast<std::size_t>(dense_tensor_bytes(type, shape));
  if (bytes == 0)
    return refuse(RefusalCode::ShapeInvalid,
                  "tensor: dimension outside [1, 2^24] or more than 2^32 elements");
  if (auto ok = bind(); !ok) return std::unexpected(ok.error());
  void* memory = nullptr;
  // In the pool, on the current stream, then this stream waited for: the tensor is at once valid for all
  // lanes. An allocation happens at preparation, rarely during playback.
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
  hazards_.forget(handle);  // freed behind all lanes
  // A future allocation at the same address does not inherit RIFE's compact flag.
  forget_rife_input(reinterpret_cast<std::uintptr_t>(memory));
  cudaStream_t free_on = stream_;
  bool ordered = free_on != nullptr;
  for (std::size_t lane = 0; lane < kLanes && ordered; ++lane) {
    const cudaStream_t other = streams_[lane];
    if (other == nullptr || other == free_on) continue;
    // One event per lane, created once: the wait set keeps the state the event had at that moment, recording
    // it again afterwards does not change it.
    cudaEvent_t& mark = free_marks_[lane];
    if (mark == nullptr && cudaEventCreateWithFlags(&mark, cudaEventDisableTiming) != cudaSuccess)
      mark = nullptr;
    ordered = mark != nullptr && cudaEventRecord(mark, other) == cudaSuccess &&
              cudaStreamWaitEvent(free_on, mark, 0) == cudaSuccess;
  }
  if (ordered && cudaFreeAsync(memory, free_on) == cudaSuccess) return;
  static_cast<void>(clear_error());
  cuda_warn(cudaFree(memory), "cudaFree");  // fallback: the earlier synchronous free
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
    // restore_rife_times will rewrite this input's instant plane on the current lane: a write, which the
    // reads still in flight on another lane precede, and which the following ones will wait for.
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
  // Whoever reads RIFE's input last decides what rife_time writes there. Each input: DistilDRBA's second
  // (pair12) also clears a flag set on its address.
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
  if (span == nullptr) return refuse(RefusalCode::DeviceMismatch, "enqueue: engine from another backend");
  return enqueue_span_fp8(*span, inputs, outputs);
}

std::expected<Fence, Refusal> CudaBackend::signal() {
  cudaEvent_t event = fences_[fence_count_ % kFences];
  ++fence_count_;
  // The barrier follows the work of all lanes.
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
  // All lanes wait: the work queued afterwards, on any of them, follows the barrier.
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
    s.name = "role " + s.name;
    out.push_back(std::move(s));
  }
  if (chain_span_) out.push_back(chain_span_->profile());
  std::erase_if(out, [](const GpuStageSummary& s) { return s.count == 0; });
  return out;
}

void CudaBackend::push_launches() {
#ifdef _WIN32
  // WDDM keeps the launches in a software batch until the next call that forces the submission: each move
  // from one stage to the next pushes the batch, not only the end of the frame. The "not ready" state is the
  // normal answer; a real error will show up again at the next CUDA call.
  if (stream_ != nullptr) static_cast<void>(cudaStreamQuery(stream_));
#endif
}

}  // namespace kirari::gpu::cuda
