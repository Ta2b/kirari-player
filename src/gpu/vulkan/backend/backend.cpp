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
#include "gpu/vulkan/backend/nets/artcnn/engine.h"
#include "gpu/vulkan/backend/nets/drba/fused_engine.h"
#include "gpu/vulkan/backend/nets/gmfss/fusion_engine.h"
#include "gpu/vulkan/backend/nets/gmfss/pair_engine.h"
#include "gpu/vulkan/backend/nets/gmfss/pieces.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/backend/nets/tfix/frames.h"
#include "gpu/vulkan/backend/nets/tfix/fused_engine.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/backend/tune/wave_choice.h"
#include "gpu/vulkan/compute/buffer.h"
#include "lower/graph.h"
#include "onnx/artcnn_native.h"
#include "onnx/drba_split.h"
#include "onnx/gmfss_fusion_pieces.h"
#include "onnx/gmfss_pair_pieces.h"
#include "onnx/neuflow_pieces.h"
#include "onnx/rife_split.h"
#include "onnx/tfix_split.h"

namespace kirari::gpu::vk {

// --- Shared helpers ---

namespace {

std::unexpected<Refusal> refuse_backend(RefusalCode code, std::string text) {
  return std::unexpected(Refusal{.code = code, .detail = std::move(text)});
}

// Dense bytes of an NCHW tensor; refusal FormatUnsupported, ShapeInvalid (dimensions outside [1, 2^24], more
// than 2^32 elements).
std::expected<std::uint64_t, Refusal> dense_bytes(TensorType type, const Shape& shape) {
  if (tensor_element_bytes(type) == 0)
    return refuse_backend(RefusalCode::FormatUnsupported, "unknown tensor type");
  const std::uint64_t bytes = dense_tensor_bytes(type, shape);  // the common bound (gpu/tensor.h)
  if (bytes == 0)
    return refuse_backend(
        RefusalCode::ShapeInvalid,
        std::format("shape {}×{}×{}×{}: dimension outside [1, 2^24] or more than 2^32 elements",
                    shape.dims[0], shape.dims[1], shape.dims[2], shape.dims[3]));
  return bytes;
}

// Safe file name for a model's identifier.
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

// Tensor allocated by alloc_tensor: its buffer, freed at destruction, once what the queue has received is
// finished. A stage that stops gives back its tensors while its last submissions are still running; an empty
// block goes back to the device at once (MemoryAllocator::release), and the GPU would read memory that was
// given back.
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
  // Stuck GPU: the buffer and its memory stay in place (Buffer and MemoryAllocator see it).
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
                          std::format("{}: integer precision not supported", model.id));
  }
  return net::BuildRequest{.onnx = model.onnx_path,
                           .model_id = model.id,
                           .model_sha256 = model.sha256,
                           .input_shape = {shapes.opt.dims.begin(), shapes.opt.dims.end()},
                           .fp16 = model.precision == TensorType::F16,
                           .strict = strict,
                           .unchecked = unchecked};
}

// An engine whose gate lacked the memory of its float twin is built again at the next openings, this many
// times: the shortage passes, but a card where the twin never fits must not build at each opening.
constexpr std::uint32_t kUnjudgedRebuilds = 3;

// Refused also when the kernels could not be checked for lack of memory: written, that choice would outlive
// the shortage.
std::expected<void, Refusal> write_artifact(const std::filesystem::path& path, const net::ArtifactData& data,
                                            std::span<const std::byte> bytes) {
  if (data.short_of_memory)
    return refuse_backend(RefusalCode::GpuMemoryExhausted, "not enough GPU memory to check its kernels");
  return net::write_file(path, bytes);
}

// The names of the GPU profile (sched/stage_clock.h). TemporalFix has its own: counted with the upscaler, the
// median of "role upscale" would no longer be a SPAN.
constexpr std::string_view kUpscaleRole = "role upscale";
constexpr std::string_view kTemporalFixRole = "role TemporalFix";
constexpr std::string_view kInterpolationRole = "role interpolation";

std::string_view role_name(EngineRole role) {
  switch (role) {
    case EngineRole::Upscale:
      return kUpscaleRole;
    case EngineRole::TemporalFix:
      return kTemporalFixRole;
    case EngineRole::Interpolation:
      return kInterpolationRole;
  }
  return kUpscaleRole;
}

std::string engine_stage(std::span<const Tensor> inputs) {
  if (inputs.empty()) return "engine";
  const auto& d = inputs[0].shape.dims;
  return std::format("engine {}×{}×{}", d[1], d[2], d[3]);
}

std::string fused_stage(std::string_view model, std::span<const Tensor> inputs) {
  if (inputs.empty()) return std::format("fused {} engine", model);
  const auto& d = inputs[0].shape.dims;
  return std::format("fused {} engine {}×{}", model, d[3], d[2]);
}

// The fused engines (RIFE, TemporalFix, DistilDRBA, GMFSS in pieces) and ArtCNN's own, each under its name in
// the GPU profile; nothing if engine is not one of them. steps: the clock of the steps inside a network, null
// in ordinary playback, where their timestamps take an image of DistilDRBA from 1.4 to 2.4 ms on an R9700.
std::optional<std::expected<void, Refusal>> enqueue_fused(Engine& engine, BackendQueue* queue,
                                                          VulkanKernelOps* ops, StageClock* steps,
                                                          std::span<const Tensor> inputs,
                                                          std::span<Tensor> outputs) {
  StageClock* clock = ops != nullptr ? ops->clock() : nullptr;
  auto* rife = dynamic_cast<RifeFusedEngine*>(&engine);
  auto* tfix = dynamic_cast<TfixFusedEngine*>(&engine);
  auto* drba = dynamic_cast<DrbaFusedEngine*>(&engine);
  auto* pair = dynamic_cast<GmfssPairEngine*>(&engine);
  auto* fusion = dynamic_cast<GmfssFusionEngine*>(&engine);
  auto* artcnn = dynamic_cast<ArtcnnEngine*>(&engine);
  if (rife == nullptr && tfix == nullptr && drba == nullptr && pair == nullptr && fusion == nullptr &&
      artcnn == nullptr)
    return std::nullopt;
  if (queue == nullptr) {
    if (rife != nullptr) rife->drop_hint();
    if (drba != nullptr) drba->drop_hint();
    return refuse_backend(RefusalCode::DeviceUnavailable, "backend queue missing");
  }
  if (rife != nullptr) {
    const StageClock::Scope role(clock, kInterpolationRole);
    const StageClock::Scope timed(clock, fused_stage("RIFE", inputs));
    if (ops == nullptr || inputs.empty()) return rife->enqueue(*queue, steps, inputs, outputs);
    return rife->enqueue(*queue, steps, inputs, outputs,
                         [&](unsigned image) { return ops->write_image(inputs[0], image); });
  }
  if (tfix != nullptr) {
    const StageClock::Scope role(clock, kTemporalFixRole);
    const StageClock::Scope timed(
        clock, tfix->window() ? "fused TemporalFix, window" : "fused TemporalFix, encoder");
    return tfix->enqueue(*queue, steps, inputs, outputs);
  }
  if (artcnn != nullptr) {
    const StageClock::Scope role(clock, kUpscaleRole);
    const StageClock::Scope timed(clock, fused_stage("ArtCNN", inputs));
    return artcnn->enqueue(*queue, inputs, outputs);
  }
  const StageClock::Scope role(clock, kInterpolationRole);
  if (pair != nullptr) {
    const StageClock::Scope timed(clock, fused_stage("GMFSS pair", inputs));
    return pair->enqueue(*queue, steps, inputs, outputs);
  }
  if (fusion != nullptr) {
    const StageClock::Scope timed(clock, fused_stage("GMFSS fusion", inputs));
    return fusion->enqueue(*queue, steps, inputs, outputs);
  }
  const StageClock::Scope timed(clock, fused_stage("DistilDRBA", inputs));
  std::array<const PlacedInput*, 2> placed{};
  for (std::size_t i = 0; ops != nullptr && i < std::min(placed.size(), inputs.size()); ++i)
    placed[i] = ops->placed(inputs[i]);
  return drba->enqueue(*queue, steps, inputs, outputs, placed);
}

// The engines that warp the images themselves, and the networks of ONNX, read them in the planes of their
// inputs: those that rife_frames left where they are are written there first.
std::expected<void, Refusal> write_images(const Engine& engine, VulkanKernelOps& ops,
                                          std::span<const Tensor> inputs, std::span<const Tensor> outputs) {
  const bool fused = dynamic_cast<const RifeFusedEngine*>(&engine) != nullptr ||
                     dynamic_cast<const DrbaFusedEngine*>(&engine) != nullptr;
  if (fused && outputs.size() == 2) return {};  // a motion
  for (const Tensor& input : inputs)
    if (auto ok = ops.write_whole(input); !ok) return ok;
  return {};
}

// The trial of the packed fp16 flush (KIRARI_AB_VK_F16P_FLUSH=16|32|64, trial registry): a bench variable
// rather than a bit of BackendInit::trials, all taken. Nothing without it; another value is discarded, in the
// log.
struct BenchFlush {
  std::uint32_t channels = 0;
  std::string_view refused;
};

BenchFlush f16p_flush_from_bench() {
  const char* value = std::getenv("KIRARI_AB_VK_F16P_FLUSH");  // env: bench
  if (value == nullptr) return {};
  const std::string_view text(value);
  for (const std::uint32_t channels : {16U, 32U, 64U})
    if (text == std::to_string(channels)) return {.channels = channels};
  return {.refused = text};
}

// A bench variable that turns a form of the kernels off ("0": the earlier path, for an ABBA) or offers it on
// every card able to run it ("1"); absent or another value, the default.
std::optional<bool> on_or_off(const char* value) {
  if (value == nullptr) return std::nullopt;
  const std::string_view text(value);
  if (text == "0") return false;
  if (text == "1") return true;
  return std::nullopt;
}

}  // namespace

// --- Adopted device and opening ---

std::expected<AdoptedDevice, Refusal> adopted_device(const GpuDevice& render) {
  if (render.api != GpuApi::Vulkan || !render.vulkan) {
    return refuse_backend(RefusalCode::DeviceMismatch, "render device without a Vulkan description");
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
  // The extra lanes: the free queues that follow the backend's, which the device's creator guarantees
  // (compute_lanes); none otherwise, a queue that was not created does not exist.
  for (std::uint32_t lane = 1; lane <= std::min(v.compute_lanes, 2U); ++lane)
    adopted.lane_queue_indices.push_back(v.compute.index + lane);
  return adopted;
}

VulkanBackend::VulkanBackend(const BackendInit& init, BackendOptions options)
    : log_(init.log), cache_dir_(init.cache_dir), options_(std::move(options)) {
  // The player asks for it through BackendInit (--profile-dispatches), the tests through BackendOptions.
  options_.profile_dispatches = options_.profile_dispatches || init.profile_dispatches;
  options_.strict_precision = options_.strict_precision || (init.trials & kStrictPrecision) != 0;
  options_.tuner.verify = options_.tuner.verify && init.kernel_check;
  // The reference of the native kernel verdict: reference kernels everywhere, without the autotuner or the
  // gate, in a separate cache so that a playback artifact never replaces it.
  if ((init.trials & kReferenceKernels) != 0) {
    reference_ = true;
    options_.autotune = false;
    if (!cache_dir_.empty()) cache_dir_ /= "reference";
  }
  // The temporaries of an interrupted write (player killed during a build) do not pile up.
  if (cache_dir_.empty()) return;
  if (const int purged = net::purge_stale_temporaries(cache_dir_ / "vulkan"); purged > 0)
    log(BackendLogLevel::Info, std::format("Vulkan cache: {} old temporary files removed", purged));
}

VulkanBackend::~VulkanBackend() {
  kernels_.reset();                                           // waits for the queue, gives back images and
                                                              // views
  if (queue_ && context_) context_->settle(queue_->lasts());  // the last submission of each lane
  save_pipelines();
}

std::vector<std::byte> VulkanBackend::saved_pipelines() {
  if (pipeline_cache_file_.empty()) return {};
  std::error_code error;
  const std::uintmax_t size = std::filesystem::file_size(pipeline_cache_file_, error);
  if (error) return {};
  if (size > kPipelineCacheCap) {
    log(BackendLogLevel::Info,
        std::format("pipeline cache of {} MB, past its bound: it starts over", size / 1'000'000));
    std::filesystem::remove(pipeline_cache_file_, error);
    return {};
  }
  const auto bytes = net::read_file(pipeline_cache_file_);
  if (!bytes) return {};
  // A damaged file (truncated, another device, wrong sum) no longer reaches the driver: empty cache, file
  // deleted. Some drivers refused to start on those bytes.
  const DeviceCaps& caps = context_->caps();
  const std::span<const std::byte> driver =
      open_pipeline_cache(*bytes, caps.vendor_id, caps.device_id, caps.pipeline_cache_uuid);
  if (driver.empty()) {
    log(BackendLogLevel::Warn, "pipeline cache unreadable: cleared");
    std::filesystem::remove(pipeline_cache_file_, error);
    return {};
  }
  pipelines_saved_ = bytes->size();
  return {driver.begin(), driver.end()};
}

void VulkanBackend::save_pipelines() {
  if (!pipelines_ || pipeline_cache_file_.empty()) return;
  const std::scoped_lock lock(pipelines_saved_mutex_);
  // All from the file, as for a network opened before: asking the driver for its cache takes milliseconds.
  const std::size_t compiled = pipelines_->compiled();
  if (pipelines_saved_ > 0 && compiled == pipelines_compiled_) return;
  const std::vector<std::byte> bytes = seal_pipeline_cache(pipelines_->serialize());
  // Written as soon as it has grown, not only at closing: a crash after an autotune does not lose it.
  if (bytes.size() > pipelines_saved_) {
    if (!net::write_file(pipeline_cache_file_, bytes)) {
      log(BackendLogLevel::Warn, "pipeline cache not written");  // a lost cache is rebuilt
      return;
    }
    pipelines_saved_ = bytes.size();
  }
  pipelines_compiled_ = compiled;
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
  // The driver's pipeline cache comes back from one launch to the next: the driver itself discards bytes that
  // are not its own (another device or another version).
  if (!cache_dir_.empty()) {
    const DeviceCaps& caps = context_->caps();
    pipeline_cache_file_ =
        cache_dir_ / "vulkan" / std::format("pipelines-{:04x}-{:04x}.bin", caps.vendor_id, caps.device_id);
  }
  auto pipelines = PipelineCache::create(*context_, saved_pipelines());
  if (!pipelines) return std::unexpected(pipelines.error());
  pipelines_ = std::move(*pipelines);
  tfix_frames_ = std::make_unique<TfixFrames>(*context_, *memory_);
  auto queue = BackendQueue::create(*context_);
  if (!queue) return std::unexpected(queue.error());
  BackendQueue& made = queue_.emplace(std::move(*queue));
  profile_ = profile_device(*context_);
  take_trials(init.trials);
  // The artifacts of a previous version of the driver or of the lowering are no longer read: a folder where
  // the same network stayed up to eight times (737 MB on an RTX 4070 Ti).
  if (!cache_dir_.empty()) {
    if (const net::Purged purged = net::purge_stale_artifacts(cache_dir_ / "vulkan", profile_);
        purged.files > 0)
      log(BackendLogLevel::Info, std::format("Vulkan cache: {} stale artifacts removed ({:.1f} MB)",
                                             purged.files, static_cast<double>(purged.bytes) / 1e6));
    if (const net::Purged unused = net::purge_unused_artifacts(cache_dir_ / "vulkan"); unused.files > 0)
      log(BackendLogLevel::Info,
          std::format("Vulkan cache: {} artifacts no longer served removed ({:.1f} MB)", unused.files,
                      static_cast<double>(unused.bytes) / 1e6));
  }
  kernels_ =
      std::make_unique<VulkanKernelOps>(*context_, *memory_, *pipelines_, made, profile_.target.f16_math);
  log(BackendLogLevel::Info,
      std::format(
          "Vulkan backend: {}, family {}, matrix units {}{}{}", context_->caps().device_name,
          name(profile_.family),
          profile_.target.matrix_units     ? "used"
          : profile_.target.matrix_m8 != 0 ? "used in products of eight rows (coopmat_m8)"
                                           : "not used",
          !profile_.matrix_hardware ? ""
          : !profile_.matrix_allowed
              ? std::format(" (present, excluded: {})",
                            matrix_units_excluded(profile_.family, profile_.driver).value_or("?"))
          : profile_.matrix_unlisted ? " (unknown family: for the layers, each checked against its direct "
                                       "kernel; not for the fused glues)"
                                     : "",
          profile_.matrix_shapes.empty() ? "" : std::format("; driver tiles: {}", profile_.matrix_shapes)));
  if (options_.autotune) settle_tables();
  return {};
}

// The tool's trials: without cooperative matrices (--vk-no-matrix), full autotuner (--vk-autotune), weights
// in columns (--vk-weights-columns); the packed fp16 flush through its bench variable
// (KIRARI_AB_VK_F16P_FLUSH); paired float16 products, weights kept in registers, by lanes or on matrices, the
// Winograd by lanes and that on matrices, products of eight rows, SPAN's blocks with their weights in
// registers, on by default under the drivers device/profile.h names, turned off or forced by
// KIRARI_AB_VK_F16_DOT2, KIRARI_AB_VK_RESIDENT, KIRARI_AB_VK_MATRIX_RESIDENT, KIRARI_AB_VK_LANE_WINO,
// KIRARI_AB_VK_MATRIX_WINO, KIRARI_AB_VK_MATRIX_M8 and KIRARI_AB_VK_RELAY.
void VulkanBackend::take_trials(std::uint32_t trials) {
  if ((trials & kTrialVkNoMatrix) != 0) drop_matrices(profile_);
  if ((trials & kTrialVkWeightsColumns) != 0) {
    log(BackendLogLevel::Info,
        allow_weights_columns(profile_)
            ? "--vk-weights-columns: matrix weights stored in columns"
            : std::format("--vk-weights-columns: no effect on the {} family", name(profile_.family)));
  }
  take_lowering_recipes(profile_);  // device/profile.h
  if (const BenchFlush flush = f16p_flush_from_bench(); flush.channels != 0) {
    set_f16p_flush(profile_, flush.channels);
    log(BackendLogLevel::Info,
        std::format("KIRARI_AB_VK_F16P_FLUSH: float16 sums of the packed direct flushed every {} channels",
                    flush.channels));
  } else if (!flush.refused.empty()) {
    log(BackendLogLevel::Warn,
        std::format("KIRARI_AB_VK_F16P_FLUSH={} set aside: 16, 32 or 64", flush.refused));
  }
  take_f16_dot2(on_or_off(std::getenv("KIRARI_AB_VK_F16_DOT2")));                // env: bench
  take_resident(on_or_off(std::getenv("KIRARI_AB_VK_RESIDENT")));                // env: bench
  take_lane_wino(on_or_off(std::getenv("KIRARI_AB_VK_LANE_WINO")));              // env: bench
  take_matrix_wino(on_or_off(std::getenv("KIRARI_AB_VK_MATRIX_WINO")));          // env: bench
  take_matrix_resident(on_or_off(std::getenv("KIRARI_AB_VK_MATRIX_RESIDENT")));  // env: bench
  take_matrix_m8(on_or_off(std::getenv("KIRARI_AB_VK_MATRIX_M8")));              // env: bench
  take_artcnn(on_or_off(std::getenv("KIRARI_AB_VK_ARTCNN")));                    // env: bench
  take_relay(on_or_off(std::getenv("KIRARI_AB_VK_RELAY")));                      // env: bench
  if ((trials & kTrialVkAutotune) != 0) {
    options_.tuner.mode = net::TuneMode::Full;
    remeasure_ = true;
  }
}

// Convs with paired float16 products (Target::f16_dot2: tiles and direct), with float16 compute. On by
// default where the device has enabled VK_VALVE_shader_mixed_float_dot_product (RADV, RDNA 2 and later: ABBA
// on RX 6500, DistilDRBA −13 % alone, −22 % behind TemporalFix). In ordinary GLSL under an AMD driver that
// lacks it, only when forced (KIRARI_AB_VK_F16_DOT2=1): its compiler fuses the pattern on RDNA 3 (amdllpc),
// never measured on a card. Separate keys (artifacts and autotuner cache), same tables: the variant keeps the
// tile settings.
void VulkanBackend::take_f16_dot2(std::optional<bool> bench) {
  if (bench == false) {
    log(BackendLogLevel::Info, "KIRARI_AB_VK_F16_DOT2=0: paired float16 products off");
    return;
  }
  const bool extension = context_->caps().enabled.mixed_float_dot;
  const bool glsl = bench == true && !extension && profile_.driver == DriverKind::AmdProprietary;
  const bool apple = !extension && profile_.driver == DriverKind::KosmicKrisp;
  if (!vk::take_f16_dot2(profile_, extension, glsl)) {
    if (bench == true)
      log(BackendLogLevel::Warn,
          "KIRARI_AB_VK_F16_DOT2=1: no effect, neither VK_VALVE_shader_mixed_float_dot_product nor "
          "an AMD driver, or fp16 missing");
    return;
  }
  log(BackendLogLevel::Info,
      apple  ? "Conv in float16 pairs with float sums"
      : glsl ? "Conv in paired float16 products in GLSL, fusion left to the compiler "
               "AMD (KIRARI_AB_VK_F16_DOT2=1)"
             : "Conv in paired float16 products (VK_VALVE_shader_mixed_float_dot_product)");
}

void VulkanBackend::take_artcnn(std::optional<bool> bench) {
  if (bench) {
    options_.artcnn = *bench ? ArtcnnBy::Kernel : ArtcnnBy::Graph;
    log(BackendLogLevel::Info, *bench ? "KIRARI_AB_VK_ARTCNN=1: ArtCNN by its kernel"
                                      : "KIRARI_AB_VK_ARTCNN=0: ArtCNN by the graph");
  } else if (options_.artcnn == ArtcnnBy::Fastest && !artcnn::suits(profile_.family)) {
    options_.artcnn = ArtcnnBy::Graph;
  }
}

// Convs whose weights stay in registers (device/profile.h): each large layer times them against its known
// choice at the first opening (net::Autotuner::duel).
void VulkanBackend::take_resident(std::optional<bool> bench) {
  if (bench == false) {
    log(BackendLogLevel::Info, "KIRARI_AB_VK_RESIDENT=0: weights kept in registers off");
    return;
  }
  if (vk::take_resident(profile_, context_->caps().subgroup_shuffle, bench == true) ||
      vk::take_resident_floats(profile_, bench == true))
    log(BackendLogLevel::Info, "Conv with weights kept in registers, timed against the known kernels");
  else if (bench == true)
    log(BackendLogLevel::Warn,
        "KIRARI_AB_VK_RESIDENT=1: no effect, cooperative matrices in use, or fp16, subgroups of 32 or 64 or "
        "their shuffles missing");
}

// The 3 × 3 convs through Winograd with one tile per lane (device/profile.h), timed likewise.
void VulkanBackend::take_lane_wino(std::optional<bool> bench) {
  if (bench == false) {
    log(BackendLogLevel::Info, "KIRARI_AB_VK_LANE_WINO=0: Winograd by lanes off");
    return;
  }
  if (vk::take_lane_wino(profile_, bench == true))
    log(BackendLogLevel::Info, "Conv through Winograd by lanes, timed against the known kernels");
  else if (bench == true)
    log(BackendLogLevel::Warn,
        "KIRARI_AB_VK_LANE_WINO=1: no effect, cooperative matrices in use, or fp16 or subgroups of 32 or 64 "
        "missing");
}

// The 3 × 3 convs through Winograd on cooperative matrices (device/profile.h), timed likewise.
void VulkanBackend::take_matrix_wino(std::optional<bool> bench) {
  if (bench == false) {
    log(BackendLogLevel::Info,
        "KIRARI_AB_VK_MATRIX_WINO=0: Winograd and windows on cooperative matrices off");
    return;
  }
  if (vk::take_matrix_wino(profile_, bench == true))
    log(BackendLogLevel::Info,
        "Conv through Winograd on cooperative matrices, timed against the known kernels");
  else if (bench == true)
    log(BackendLogLevel::Warn,
        "KIRARI_AB_VK_MATRIX_WINO=1: no effect, matrices of 16 × 16 × 16, fp16 or subgroups of 32 missing");
  else if (vk::take_matrix_window(profile_))
    log(BackendLogLevel::Info,
        "Conv by windows of the input on cooperative matrices, timed against the known kernels");
}

// The convs whose weights stay in the registers of the subgroups, on cooperative matrices (device/profile.h),
// timed likewise.
void VulkanBackend::take_matrix_resident(std::optional<bool> bench) {
  if (bench == false) {
    log(BackendLogLevel::Info, "KIRARI_AB_VK_MATRIX_RESIDENT=0: matrix weights kept in registers off");
    return;
  }
  if (vk::take_matrix_resident(profile_, bench == true))
    log(BackendLogLevel::Info, "Conv with matrix weights kept in registers, timed against the known kernels");
  else if (bench == true)
    log(BackendLogLevel::Warn,
        "KIRARI_AB_VK_MATRIX_RESIDENT=1: no effect, matrices of 16 × 16 × 16, fp16 or subgroups of 32 "
        "missing");
}

// The convs on products of eight rows (device/profile.h), timed likewise.
void VulkanBackend::take_matrix_m8(std::optional<bool> bench) {
  if (bench == false) {
    log(BackendLogLevel::Info, "KIRARI_AB_VK_MATRIX_M8=0: products of eight rows off");
    return;
  }
  if (vk::take_matrix_m8(profile_, bench == true))
    log(BackendLogLevel::Info, "Conv on products of eight rows, timed against the known kernels");
  else if (bench == true)
    log(BackendLogLevel::Warn,
        "KIRARI_AB_VK_MATRIX_M8=1: no effect, matrices of 8 × 16 × 16 or 8 × 8 × 16 or their subgroups "
        "missing, "
        "or tiles of 16 × 16 × 16 in use");
}

// The kernels of SPAN's blocks that keep their weights in registers (device/profile.h), timed likewise.
void VulkanBackend::take_relay(std::optional<bool> bench) {
  if (bench == false) {
    log(BackendLogLevel::Info, "KIRARI_AB_VK_RELAY=0: SPAN's blocks with their weights in registers off");
    return;
  }
  if (vk::take_relay(profile_))
    log(BackendLogLevel::Info,
        std::format("SPAN's blocks with their weights in registers, one group for each of {} units, timed "
                    "against the known kernels",
                    profile_.target.compute_units));
  else if (bench == true)
    log(BackendLogLevel::Warn,
        "KIRARI_AB_VK_RELAY=1: no effect, not a GeForce RTX under NVIDIA's driver, or its matrices, fp16 or "
        "the count of its units missing");
}

// The card's table in the log. Nothing is measured without --vk-autotune, table or not, but for the duels of
// the new kernels (take_resident, take_lane_wino, take_matrix_wino, take_matrix_resident, take_matrix_m8,
// take_relay): a card without its own table takes the choice deduced from its family's rule
// (tune/deduced.h), not the table of another card.
// Measuring each layer took minutes per network and, at 1080p, tens of GB of RAM.
void VulkanBackend::settle_tables() {
  const net::PresetSelection tables =
      net::select_presets(net::preset_tables(), profile_.family, profile_.driver, profile_.stable_key,
                          net::candidate_set(profile_.target), net::kLoweringVersion);
  for (const std::string& line : tables.ignored) log(BackendLogLevel::Info, line);
  log(BackendLogLevel::Info, remeasure_ ? "--vk-autotune: each layer is measured, tables set aside"
                                        : net::describe(tables, profile_.family));
  if (!options_.tuner.verify)
    log(BackendLogLevel::Info,
        "kernels not checked (box unticked): no gate, float sums only for interpolation and TemporalFix");
}

// --- Capabilities ---

void VulkanBackend::log(BackendLogLevel level, std::string_view message) const {
  if (log_) log_(level, message);
}

BackendCaps VulkanBackend::capabilities() const {
  const DeviceCaps& caps = context_->caps();
  return {.name = "vulkan",
          .device_name = caps.device_name,
          .driver_version = caps.driver_info,
          // The glue kernels read and write FP16 tensors.
          .rife_fused = profile_.target.f16_storage,
          .drba_fused = profile_.target.f16_storage,
          // GMFSS's two graphs go through the generic network path, the splitting through CAS.
          .gmfss = profile_.target.f16_storage,
          .lanes = queue_ ? queue_->lanes() : 1,
          // warp_blend_ring and warp_blend_poses_ring: the warp writes the slot, like write_ring.
          .ring_targets = true};
}

// --- Build and quality gate ---

std::expected<net::BuildRequest, Refusal> VulkanBackend::request_for(const ModelSpec& model,
                                                                     const ShapeSet& shapes) const {
  return request_of(model, shapes, options_.strict_precision, !options_.tuner.verify);
}

std::expected<Artifact, Refusal> VulkanBackend::build(const ModelSpec& model, const ShapeSet& shapes,
                                                      Progress& progress) {
  if (cache_dir_.empty()) return refuse_backend(RefusalCode::CacheIo, "no cache folder for the artifacts");
  if (progress.stop.stop_requested()) return refuse_backend(RefusalCode::Cancelled, "build cancelled");
  if (onnx::is_rife_fused_manifest(model.onnx_path)) return build_rife_fused(model, shapes, progress);
  if (onnx::is_drba_fused_manifest(model.onnx_path)) return build_drba_fused(model, shapes, progress);
  if (onnx::is_tfix_fused_manifest(model.onnx_path)) return build_tfix_fused(model, shapes, progress);
  if (onnx::is_manifest_of(onnx::kGmfssPairCut, model.onnx_path) ||
      onnx::is_manifest_of(onnx::kNeuflowPairCut, model.onnx_path) ||
      onnx::is_manifest_of(onnx::kGmfssFusionCut, model.onnx_path))
    return build_gmfss(model, shapes, progress);
  // The reference of a verdict is the graph.
  const Shape& shape = shapes.opt;
  if (!reference_ && options_.artcnn != ArtcnnBy::Graph && model.precision == TensorType::F16 &&
      shapes.min == shape && shapes.max == shape && shape.dims[0] == 1 && shape.dims[1] == 3 &&
      dense_tensor_bytes(TensorType::F16, shape) != 0)
    if (const auto net = read_artcnn(model.onnx_path)) return build_artcnn(model, shapes, progress, *net);
  return build_graph(model, shapes, progress);
}

std::expected<Artifact, Refusal> VulkanBackend::build_graph(const ModelSpec& model, const ShapeSet& shapes,
                                                            Progress& progress) {
  auto request = request_for(model, shapes);
  if (!request) return std::unexpected(request.error());
  return build_request(model, *request, progress);
}

// An artifact already built and still valid for this device and these shaders serves as is, except under
// --vk-autotune, which re-measures what the tables had chosen. Nothing is lowered here: load does it, once,
// to store the weights.
bool VulkanBackend::reuse(const ModelSpec& model, Artifact& artifact, std::uint32_t& unjudged) const {
  auto bytes = net::read_file(artifact.path);
  if (!bytes) return false;
  auto data = net::deserialize(*bytes);
  if (!data || !net::check_artifact(*data, profile_)) return false;
  if (data->unjudged > 0 && data->unjudged <= kUnjudgedRebuilds) {
    unjudged = data->unjudged;
    log(BackendLogLevel::Info, std::format("{}: its gate lacked GPU memory, engine built again ({} of {})",
                                           model.id, unjudged, kUnjudgedRebuilds));
    return false;
  }
  artifact.reduced = data->notice;  // said at each launch, not only at build time
  artifact.reused = true;
  log_reused(model, *data);
  net::touch_artifact(artifact.path);  // served: kept by purge_unused_artifacts
  const std::size_t size = bytes->size();
  net::CheckedArtifacts::shared().keep(artifact.path, profile_.key, std::move(*data), size);  // C45-07
  return true;
}

std::expected<Artifact, Refusal> VulkanBackend::build_request(const ModelSpec& model,
                                                              const net::BuildRequest& request,
                                                              Progress& progress) {
  const std::uint64_t key = net::artifact_key(request, profile_);
  Artifact artifact{
      .cache_key = std::format("{:016x}", key),
      .path = cache_dir_ / "vulkan" / std::format("{}-{:016x}.ajpvk", file_stem(model.id), key)};
  std::uint32_t unjudged = 0;
  if (!remeasure_ && reuse(model, artifact, unjudged)) return artifact;
  net::TrialGuard guard(cache_dir_ / "vulkan" / "unfinished.tsv", profile_);
  for (const std::string& variant : guard.barred())
    log(BackendLogLevel::Warn,
        std::format("{}: kernel {} not tried, {} openings in a row stopped while this card tried it under "
                    "this driver (unfinished.tsv in the engine cache, to delete to try it again)",
                    model.id, variant, net::kMaxUnfinished));
  auto built = build_anew(model, request, std::move(artifact), unjudged, guard, progress);
  if (!context_->lost()) guard.end();
  return built;
}

std::expected<Artifact, Refusal> VulkanBackend::build_anew(const ModelSpec& model,
                                                           const net::BuildRequest& request,
                                                           Artifact artifact, std::uint32_t unjudged,
                                                           net::TrialGuard& guard, Progress& progress) {
  const auto started = std::chrono::steady_clock::now();  // the duration can be read in the log
  std::optional<net::Autotuner> tuner;
  if (options_.autotune) {
    net::TunerOptions tuning = options_.tuner;
    tuning.strict = request.strict || request.float_sums;
    tuning.guard = &guard;
    tuner.emplace(*context_, *memory_, *pipelines_, profile_, cache_dir_ / "vulkan" / "autotune.tsv", tuning);
  }
  auto data =
      net::build_network(request, profile_, tuner ? &*tuner : nullptr, progress.report, progress.stop);
  if (tuner) save_measurements(*tuner);
  if (!data) return std::unexpected(data.error());
  if (reference_) {
    if (auto ok = to_reference_kernels(*data); !ok) return std::unexpected(ok.error());
  }
  if (tuner) {
    data->short_of_memory = tuner->short_of_memory();
    for (const std::string& line : tuner->decisions()) log(BackendLogLevel::Debug, model.id + ": " + line);
  }
  // "Check kernels" unchecked: no gate; the autotuner only kept float sums, plus coopmat_acc16 for SPAN.
  if (tuner && options_.tuner.verify) {
    auto verdict = gate(model, *data, &*tuner, &progress, request.strict);
    if (!verdict) return std::unexpected(verdict.error());
    // The ranks of a table are recorded layer by layer: each agrees on its own, their sum can end up too far
    // from the float computation. RIFE 4.25 under a fully recorded table (RTX 4070 Ti): encoder with
    // reference kernels, block 3 with float sums, 4.91 → 5.47 ms per frame.
    if (*verdict > net::GateVerdict::GivenBack && tuner->from_table() > 0) {
      if (auto ok = without_table(model, request, *data, *verdict, guard, progress); !ok)
        return std::unexpected(ok.error());
    }
    if (options_.tuner.duels) {
      if (auto ok = settle_waves(model, *data, guard, progress.stop); !ok) return std::unexpected(ok.error());
    }
  } else if (tuner) {
    announce_reduced(model, *data, net::Gated{}, &*tuner);
  }
  if (data->unjudged > 0) data->unjudged += unjudged;
  // After a device loss, the layer checks failed and each went back to its direct kernel: such an engine is
  // not written, the build is redone at the next launch.
  if (context_->lost())
    return std::unexpected(
        Refusal{RefusalCode::DeviceLost, std::format("{}: device lost during the build", model.id)});
  announce_half_storage(model, *data);
  artifact.reduced = data->notice;
  // A network built in memory serves even when its file is not written (disk full, read-only cache folder,
  // kernels not checked): load() takes it from the store, and the next opening builds it again.
  std::vector<std::byte> bytes = net::serialize(*data);
  if (auto ok = write_artifact(artifact.path, *data, bytes); !ok) {
    log(BackendLogLevel::Warn,
        std::format("{}: engine not kept on disk ({}), it serves for this playback and is built again at "
                    "the next opening",
                    model.id, ok.error().detail));
    net::CheckedArtifacts::shared().keep(artifact.path, profile_.key, std::move(*data), bytes.size());
    if (progress.report) progress.report(1.0F, "done");
    return artifact;
  }
  save_pipelines();  // the pipelines of the autotune and of the gate
  if (progress.report) progress.report(1.0F, "done");
  log(BackendLogLevel::Info,
      std::format("{} built in {:.1f} s: {} nodes, {} dispatches{}", model.id,
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
                  data->graph.nodes.size(), data->dispatches.size(),
                  tuner ? std::format(", {} layers measured, {} from the table, {} by default, "
                                      "{} kinds timed against a new kernel, {} won, "
                                      "{} variants set aside (mismatching output), "
                                      "{} from their probe, {} choices rechecked under this driver ({}, {})",
                                      tuner->measured(), tuner->from_table(), tuner->defaulted(),
                                      tuner->duels(), tuner->duels_won(), tuner->rejected(), tuner->pruned(),
                                      tuner->reverified(), name(profile_.family), profile_.driver_build)
                        : ""));
  return artifact;
}

// Gate played or not, the float16 computation of a float32 network is announced.
void VulkanBackend::announce_half_storage(const ModelSpec& model, net::ArtifactData& data) const {
  data.notice.half_storage = data.half_storage;
  if (data.half_storage)
    log(BackendLogLevel::Warn, std::format("{}: float32 network computed in float16 to gain speed (loss "
                                           "against float32 and gain not measured)",
                                           model.id));
}

// The gate's lines are only written at build time: without this one, the log of a later session could not
// tell a slow card from a network the gate sent back to the reference kernels (three times slower).
void VulkanBackend::log_reused(const ModelSpec& model, const net::ArtifactData& data) const {
  std::size_t at_reference = 0;
  if (auto reference = net::reference_choices(data.graph, profile_.target);
      reference && reference->size() == data.choices.size()) {
    for (std::size_t i = 0; i < data.choices.size(); ++i)
      if (data.choices[i] == (*reference)[i]) ++at_reference;
  }
  const PrecisionNotice& notice = data.notice;
  const std::string reduced = notice.layers == 0 ? std::string()
                              : notice.loss_measured
                                  ? std::format(", reduced precision on {} layers ({:.1f} dB against float)",
                                                notice.layers, notice.loss_db)
                                  : std::format(", reduced precision on {} layers", notice.layers);
  log(BackendLogLevel::Info,
      std::format("{}: engine read from the cache, {} of {} nodes at their reference kernel{}{}", model.id,
                  at_reference, data.choices.size(), reduced,
                  data.half_storage ? ", float32 network computed in float16" : ""));
}

// The autotuner's measurements, saved after a build; a cache that cannot be written only costs them.
void VulkanBackend::save_measurements(const net::Autotuner& tuner) const {
  if (auto ok = tuner.save(); !ok)
    log(BackendLogLevel::Warn, std::format("autotune cache not written ({})", ok.error().detail));
}

// The direct kernel of each layer, float sums (net::reference_choices): the reference of the verdict.
std::expected<void, Refusal> VulkanBackend::to_reference_kernels(net::ArtifactData& data) const {
  auto reference = net::reference_choices(data.graph, profile_.target);
  if (!reference) return std::unexpected(reference.error());
  auto program = net::lower(data.graph, *reference, profile_.target);
  if (!program) return std::unexpected(program.error());
  data.choices = std::move(*reference);
  data.waves = 1;
  data.dispatches = std::move(program->dispatches);
  data.shaders = net::shader_hashes(data.dispatches);
  return {};
}

std::expected<net::GateVerdict, Refusal> VulkanBackend::gate(const ModelSpec& model, net::ArtifactData& data,
                                                             const net::Autotuner* tuner,
                                                             const Progress* progress,
                                                             std::optional<bool> strict) {
  data.notice = {.half_storage = data.half_storage};
  // The reference kernels everywhere, when the autotuner's choices cannot be checked.
  const auto to_reference = [&](std::string_view why) -> std::expected<net::GateVerdict, Refusal> {
    log(BackendLogLevel::Warn, std::format("{}: {}, reference kernels everywhere", model.id, why));
    if (auto ok = to_reference_kernels(data); !ok) return std::unexpected(ok.error());
    return net::GateVerdict::Reference;
  };
  const net::GateWatch watch{.stop = progress != nullptr ? progress->stop : std::stop_token{},
                             .report = progress != nullptr ? progress->report : nullptr,
                             .from = net::layers_share(tuner),
                             .to = 1.0F};
  const std::vector<net::KernelChoice> known =
      tuner != nullptr ? tuner->known_choices(data.choices) : std::vector<net::KernelChoice>{};
  auto gated = net::gate_network(*context_, *memory_, *pipelines_, data.graph, data.choices, profile_.target,
                                 watch, strict.value_or(options_.strict_precision), known);
  // A stop goes through the gate, as does a network that its non-finite values prevent from being judged and
  // a lost device: none of these is settled by the reference kernels, which an artifact would then keep for
  // good (RX 6500: SPAN at 1080p taken again at 1.26 s per frame instead of 0.4 s).
  if (!gated &&
      (gated.error().code == RefusalCode::Cancelled || gated.error().code == RefusalCode::GraphInvalid ||
       gated.error().code == RefusalCode::DeviceLost))
    return std::unexpected(gated.error());
  if (!gated) {
    if (gated.error().code == RefusalCode::GpuMemoryExhausted) data.short_of_memory = true;
    return to_reference(std::format("end-to-end gate not played ({})", gated.error().detail));
  }
  data.unjudged = gated->unjudged && gated->unjudged->code == RefusalCode::GpuMemoryExhausted ? 1 : 0;
  if (gated->unjudged) {
    log(BackendLogLevel::Warn, std::format("{}: gate judged without the float computation ({}), against the "
                                           "reference kernels",
                                           model.id, gated->unjudged->detail));
  }
  if (gated->fallback.empty()) {
    log(BackendLogLevel::Info,
        gated->against_float
            ? std::format(
                  "{}: end-to-end gate passed ({:.1f} dB against the float computation, {:.1f} dB for the "
                  "reference kernels)",
                  model.id, gated->db, gated->floor_db)
            : std::format("{}: end-to-end gate passed (gap {:.4f})", model.id, gated->drift));
    announce_reduced(model, data, *gated, tuner);
    return gated->verdict;
  }
  auto program = net::lower(data.graph, gated->choices, profile_.target);
  if (!program) return to_reference(std::format("gate fallback refused ({})", program.error().detail));
  log(BackendLogLevel::Warn,
      std::format("{}: network output too far from the reference, {}", model.id, gated->fallback));
  data.choices = std::move(gated->choices);
  data.waves = 1;
  data.dispatches = std::move(program->dispatches);
  data.shaders = net::shader_hashes(data.dispatches);
  announce_reduced(model, data, *gated, tuner);
  return gated->verdict;
}

void VulkanBackend::announce_reduced(const ModelSpec& model, net::ArtifactData& data, const net::Gated& gated,
                                     const net::Autotuner* tuner) const {
  const auto measured = tuner ? std::span(tuner->reduced()) : std::span<const net::ReducedChoice>();
  if (const std::string notice = net::reduced_precision_notice(model.id, data.choices, gated, measured);
      !notice.empty())
    log(BackendLogLevel::Warn, notice);
  data.notice = net::precision_notice(data.choices, gated, measured);
  data.notice.half_storage = data.half_storage;
}

std::expected<void, Refusal> VulkanBackend::without_table(const ModelSpec& model,
                                                          const net::BuildRequest& request,
                                                          net::ArtifactData& data, net::GateVerdict verdict,
                                                          net::TrialGuard& guard, Progress& progress) {
  net::TunerOptions tuning = options_.tuner;
  tuning.strict = request.strict || request.float_sums;
  tuning.guard = &guard;
  net::Autotuner deduced(*context_, *memory_, *pipelines_, profile_, cache_dir_ / "vulkan" / "autotune.tsv",
                         tuning, std::span<const net::PresetTable>{});
  // The bar stays where the gate left it: the rebuild does not restart it from zero.
  Progress quiet{.report = nullptr, .stop = progress.stop};
  auto other = net::build_network(request, profile_, &deduced, nullptr, progress.stop);
  save_measurements(deduced);
  if (other) other->short_of_memory = deduced.short_of_memory();
  std::expected<net::GateVerdict, Refusal> other_verdict =
      other ? gate(model, *other, &deduced, &quiet, request.strict)
            : std::expected<net::GateVerdict, Refusal>(std::unexpected(other.error()));
  if (!other_verdict) {
    const RefusalCode code = other_verdict.error().code;
    if (code == RefusalCode::Cancelled || code == RefusalCode::DeviceLost)
      return std::unexpected(other_verdict.error());
    if (code == RefusalCode::GpuMemoryExhausted) data.short_of_memory = true;
    log(BackendLogLevel::Warn, std::format("{}: deduced choices not built ({}), the table's kept", model.id,
                                           other_verdict.error().detail));
    return {};
  }
  // On a tie, the table: its ranks are measured, the deduced choices are not.
  if (*other_verdict >= verdict) {
    data.short_of_memory = data.short_of_memory || other->short_of_memory;
    log(BackendLogLevel::Info,
        std::format("{}: deduced choices not received better by the gate, the table's kept", model.id));
    return {};
  }
  log(BackendLogLevel::Info,
      std::format("{}: the table's choices refused together by the gate, deduced choices kept", model.id));
  data = std::move(*other);
  return {};
}

std::expected<void, Refusal> VulkanBackend::settle_waves(const ModelSpec& model, net::ArtifactData& data,
                                                         net::TrialGuard& guard,
                                                         const std::stop_token& stop) {
  // Its kernels have float16 sums: never under the strict gate (tune/deduced.h, challengers).
  if (data.strict) return {};
  auto trials = net::wave_trials(data.graph, data.choices, profile_.target);
  if (!trials) return std::unexpected(trials.error());
  if (trials->empty()) return {};
  // Like the kernels of a duel: written down before they run, and not at all if they have stopped this card.
  for (std::size_t node = 0; node < data.choices.size(); ++node) {
    const net::KernelChoice& other = trials->back().choices[node];
    if (other != data.choices[node] && (guard.barred(other.variant) || !guard.enter(other.variant)))
      return {};
  }
  auto choice = net::choose_waves(*context_, *memory_, *pipelines_, data.graph, profile_.target,
                                  std::move(*trials), data.strict, stop);
  if (!choice) {
    const RefusalCode code = choice.error().code;
    if (code == RefusalCode::Cancelled || code == RefusalCode::DeviceLost)
      return std::unexpected(choice.error());
    if (code == RefusalCode::GpuMemoryExhausted) data.short_of_memory = true;
    log(BackendLogLevel::Warn,
        std::format("{}: waves not timed ({}), layer after layer", model.id, choice.error().detail));
    return {};
  }
  log(BackendLogLevel::Info, std::format("{}: {}", model.id, net::waves_line(*choice)));
  if (choice->kept.waves == 1 && choice->kept.choices == data.choices) return {};
  data.waves = choice->kept.waves;
  data.choices = std::move(choice->kept.choices);
  data.dispatches = std::move(choice->kept.program.dispatches);
  data.shaders = net::shader_hashes(data.dispatches);
  const bool half_storage = data.notice.half_storage;
  const double db = choice->given_back > 0 ? choice->kept_db : choice->waves_db;
  data.notice = net::precision_notice(data.choices, {.against_float = true, .db = db}, {});
  data.notice.half_storage = half_storage;
  return {};
}

// --- Loading an engine ---

std::expected<std::vector<std::unique_ptr<VulkanEngine>>, Refusal> VulkanBackend::load_pieces(
    std::span<const std::string> artifacts) {
  std::vector<net::ArtifactData> data;
  std::vector<net::Program> programs;
  for (const std::string& path : artifacts) {
    auto read = read_artifact(core::path_from_utf8(path));
    if (!read) return std::unexpected(std::move(read.error()));
    auto program = net::lower(read->graph, read->choices, profile_.target, read->waves);
    if (!program) return std::unexpected(std::move(program.error()));
    data.push_back(std::move(*read));
    programs.push_back(std::move(*program));
  }
  // Each piece has two or three pipelines of its own: too few to occupy the threads.
  net::prepare_pipelines(*pipelines_, programs);
  std::vector<std::unique_ptr<VulkanEngine>> pieces;
  for (std::size_t i = 0; i < artifacts.size(); ++i) {
    auto loaded = load_network(Artifact{.cache_key = {}, .path = core::path_from_utf8(artifacts[i])},
                               std::move(data[i]), std::move(programs[i]));
    if (!loaded) return std::unexpected(std::move(loaded.error()));
    pieces.push_back(std::move(*loaded));
  }
  return pieces;
}

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load(const Artifact& artifact) {
  if (rife_fused_artifact_key_parse(artifact.cache_key)) return load_rife_fused(artifact);
  if (drba_fused_artifact_key_parse(artifact.cache_key)) return load_drba_fused(artifact);
  if (tfix_fused_artifact_key_parse(artifact.cache_key)) return load_tfix_fused(artifact);
  if (auto gmfss = load_gmfss(artifact)) return std::move(*gmfss);
  if (const auto key = artcnn_artifact_key_parse(artifact.cache_key)) return load_artcnn(artifact, *key);
  auto data = read_artifact(artifact.path);
  if (!data) return std::unexpected(std::move(data.error()));
  auto program = net::lower(data->graph, data->choices, profile_.target, data->waves);
  if (!program) return std::unexpected(std::move(program.error()));
  return load_network(artifact, std::move(*data), std::move(*program));
}

std::expected<net::ArtifactData, Refusal> VulkanBackend::read_artifact(
    const std::filesystem::path& path) const {
  // The one that build() has just checked, through this instance or another one of the module: neither read
  // back nor deserialized. The check is redone, for this instance's profile.
  if (auto taken = net::CheckedArtifacts::shared().take(path, profile_.key);
      taken && net::check_artifact(*taken, profile_))
    return std::move(*taken);
  auto bytes = net::read_file(path);
  if (!bytes) return std::unexpected(bytes.error());
  auto data = net::deserialize(*bytes);
  if (!data) return std::unexpected(data.error());
  if (auto ok = net::check_artifact(*data, profile_); !ok) return std::unexpected(ok.error());
  return std::move(*data);
}

std::expected<std::unique_ptr<VulkanEngine>, Refusal> VulkanBackend::load_network(const Artifact& artifact,
                                                                                  net::ArtifactData data,
                                                                                  net::Program program) {
  // Same graph, choices, device and shaders, but a lowering that changed without changing version: today's
  // program serves, and the artifact is rewritten for it.
  if (std::vector<net::ShaderHash> shaders = net::shader_hashes(program.dispatches);
      program.dispatches != data.dispatches || shaders != data.shaders) {
    log(BackendLogLevel::Warn, std::format("{}: program rebuilt differently from its build, artifact "
                                           "rewritten",
                                           core::to_utf8(artifact.path.filename())));
    data.dispatches = program.dispatches;
    data.shaders = std::move(shaders);
    // A program the gate has never seen does not serve without it: it replays as at build time, under the
    // rule of its build (strict or not, ArtifactData::strict), and its possible fallback (reference kernels)
    // gives the loaded program.
    if (options_.autotune && options_.tuner.verify) {
      if (auto ok =
              gate(ModelSpec{.id = core::to_utf8(artifact.path.stem())}, data, nullptr, nullptr, data.strict);
          !ok)
        return std::unexpected(ok.error());
      if (data.dispatches != program.dispatches) {
        auto fallback = net::lower(data.graph, data.choices, profile_.target, data.waves);
        if (!fallback) return std::unexpected(fallback.error());
        program = std::move(*fallback);
      }
    }
    if (auto ok = write_artifact(artifact.path, data, net::serialize(data)); !ok)
      log(BackendLogLevel::Warn, ok.error().detail);
  }
  net::NetEngineOptions engine_options{.profile_dispatches = options_.profile_dispatches};
  // The log is copied, not the backend: the engine writes its table at its destruction.
  if (options_.profile_dispatches && log_) {
    engine_options.log = [log = log_](std::string_view text) { log(BackendLogLevel::Info, text); };
  }
  auto engine = net::NetEngine::create(*context_, *memory_, *pipelines_, std::move(data.graph),
                                       std::move(program), std::move(engine_options));
  if (!engine) return std::unexpected(engine.error());
  save_pipelines();
  return std::make_unique<VulkanEngine>(std::move(*engine), role_name(artifact.role));
}

// --- Tensors, submission and barriers ---

std::expected<std::unique_ptr<TensorBuffer>, Refusal> VulkanBackend::alloc_tensor(TensorType type,
                                                                                  const Shape& shape) {
  auto dense = dense_bytes(type, shape);
  if (!dense) return std::unexpected(dense.error());
  // Rounded to 4 bytes: the kernels read and write 32-bit words.
  const std::uint64_t bytes = (*dense + 3) / 4 * 4;
  auto buffer = Buffer::create(*context_, *memory_, bytes, MemoryUse::Device);
  if (!buffer) return std::unexpected(buffer.error());
  return std::make_unique<VulkanTensorBuffer>(*context_, std::move(*buffer), type, shape);
}

std::expected<void, Refusal> VulkanBackend::enqueue(Engine& engine, std::span<const Tensor> inputs,
                                                    std::span<Tensor> outputs) {
  // The GPU profile (sched/stage_clock.h): the engine, and its role.
  StageClock* clock = kernels_ ? kernels_->clock() : nullptr;
  StageClock* steps = options_.profile_dispatches ? clock : nullptr;
  if (kernels_) {
    if (auto ok = write_images(engine, *kernels_, inputs, outputs); !ok) return ok;
  }
  if (auto fused = enqueue_fused(engine, queue_ ? &*queue_ : nullptr, kernels_.get(), steps, inputs, outputs))
    return *fused;
  auto* vulkan = dynamic_cast<VulkanEngine*>(&engine);
  if (vulkan == nullptr) return refuse_backend(RefusalCode::InputMismatch, "engine from another backend");
  net::NetEngine& net = vulkan->net();
  const lower::Graph& graph = net.graph();
  if (inputs.size() != graph.inputs.size() || outputs.size() != graph.outputs.size()) {
    return refuse_backend(RefusalCode::InputMismatch,
                          std::format("{} inputs and {} outputs, {} and {} expected", inputs.size(),
                                      outputs.size(), graph.inputs.size(), graph.outputs.size()));
  }
  // Each tensor has the type and NCHW shape of its input or output in the graph.
  const std::span<BufferView> views = vulkan->io_views();
  std::size_t at = 0;
  const auto check = [&](const Tensor& t, lower::TensorId id) -> std::expected<void, Refusal> {
    const lower::Tensor& want = graph.tensors[id];
    const TensorType type = want.type == lower::DataType::F16 ? TensorType::F16 : TensorType::F32;
    const bool shape_ok = want.dims.size() == 4 && std::ranges::equal(want.dims, t.shape.dims);
    if (t.type != type || !shape_ok || t.handle == 0) {
      return refuse_backend(
          RefusalCode::InputMismatch,
          std::format("{}: tensor {} {}, {} {} expected", want.name,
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
  if (!queue_) return refuse_backend(RefusalCode::DeviceUnavailable, "backend queue missing");
  const StageClock::Scope role(clock, vulkan->role());
  const StageClock::Scope timed(clock, engine_stage(inputs));
  return queue_->submit(**recording);
}

std::expected<Fence, Refusal> VulkanBackend::signal() {
  if (!queue_) return refuse_backend(RefusalCode::DeviceUnavailable, "backend queue missing");
  // All lanes joined: the barrier follows everything that was submitted.
  auto last = queue_->joined();
  if (!last) return std::unexpected(last.error());
  if (auto ok = queue_->flush(); !ok) return std::unexpected(ok.error());  // waited for elsewhere
  return Fence{.handle = handle_value(last->semaphore), .value = last->value};
}

std::expected<void, Refusal> VulkanBackend::wait(const Fence& fence) {
  if (fence.handle == 0) return {};
  if (!queue_) return refuse_backend(RefusalCode::DeviceUnavailable, "backend queue missing");
  queue_->wait({.semaphore = detail::to_semaphore(fence.handle), .value = fence.value});
  return {};
}

}  // namespace kirari::gpu::vk
