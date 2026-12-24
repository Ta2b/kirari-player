// Interface of an inference backend. Each backend is a library loaded at run time (kirari_backend_<name>.so /
// .dll), installed only if the user chose it: the player starts without CUDA.
//
// The boundary passes C++ types (std::string, std::function, std::expected…): a backend is built with the
// same standard library as the player, which the kBackendLayout fingerprint checks at load time. No exception
// crosses it: every error comes back as a Refusal, and the extern "C" entry points are noexcept.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>
#include <version>

#include "core/frame.h"
#include "core/gpu_device.h"
#include "core/ring.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"
#include "gpu/lanes.h"
#include "gpu/tensor.h"
#include "kernels/spec/span_tiles.h"

namespace kirari::gpu {

// Version of this interface. A backend of another version is refused at load time. Any virtual added to or
// moved in KernelOps or Backend, any field added to or removed from a type that crosses the boundary, and any
// change to the RefusalCode numbers needs a new version: an older module would call the wrong entry or read
// another layout. The kBackendLayout fingerprint catches what a forgotten version lets through.
inline constexpr int kBackendAbi = 86;

using DeviceUuid = kirari::DeviceUuid;

// A backend logs through BackendInit::log, which app links to log_channel("backend") (core/log.h); its
// channels go there through install_module_log_sinks. The callback never throws.
enum class BackendLogLevel : std::uint8_t { Debug, Info, Warn, Error };
using BackendLog = std::function<void(BackendLogLevel level, std::string_view message)>;

// The bits of BackendInit::trials, one per trial or setting, so that a new one does not raise kBackendAbi (an
// installed backend module stays valid). A removed bit is never reused: bits 0, 2, 3, 5 to 12, 14 to 21 and
// 25 to 30 are reserved.
// Precision asked for (app/play/settings/settings.h, strict_precision: "Quality · FP32" in the Precision
// list, or SPAN's Quality notch): the Vulkan engine gate keeps a reduced precision only within 0.5 dB of the
// reference kernels, even when the loss does not show (vulkan/backend/tune/gate.h). Read by the Vulkan
// backend; no effect elsewhere.
inline constexpr std::uint32_t kStrictPrecision = 1U << 1U;
inline constexpr std::uint32_t kDisableSharp1Winograd = 1U << 13U;
// --vk-no-matrix (tool): the Vulkan backend acts as if the card had no cooperative matrices, like
// an RX 6500 or an Intel UHD, to check the kernels and the autotuner of those cards on a machine that has
// them. Its artifacts and measurements live apart. Read by the Vulkan backend; no effect elsewhere.
inline constexpr std::uint32_t kTrialVkNoMatrix = 1U << 22U;
// --vk-autotune (tool): the Vulkan backend measures each layer (TuneMode::Full) instead of taking the preset
// tables of its family, and rebuilds its networks; its cache (autotune.tsv) is what
// tools/vk/presets_from_cache.py draws the tables from. Read by the Vulkan backend; no effect elsewhere.
inline constexpr std::uint32_t kTrialVkAutotune = 1U << 23U;
// The reference of the native kernel verdict (app/play/live/chain_verdict.h): the Vulkan backend builds each
// network with the reference kernels (the direct kernel of each layer, float sums), without the autotuner or
// the gate; its artifacts live apart. Read by the Vulkan backend; no effect elsewhere.
inline constexpr std::uint32_t kReferenceKernels = 1U << 24U;
// --vk-weights-columns (trial): on RDNA 3 and 4 (device/family.h,
// matrix_b_columns_suited), the Vulkan backend stores the weights of the coopmat and cN_wino variants in
// columns in each tile, and reads them that way. Same computation, other layout; artifacts and measurements
// apart. Read by the Vulkan backend; no effect elsewhere.
inline constexpr std::uint32_t kTrialVkWeightsColumns = 1U << 31U;
// --vk-coopmat-m8 (trial): opens the coopmat_m8 variant (8 × 16 × 16 tiles, Intel Xe2 under ANV) to the
// player. Closed by default as long as no B580 or Lunar Lake has run it: a shared-memory mismatch had lost
// the device on a neighbouring kernel. Read by the Vulkan backend; no effect elsewhere.
inline constexpr std::uint32_t kTrialVkCoopmatM8 = 1U << 4U;

// What the player passes to kirari_backend_create. The backend keeps what it needs from render, cache_dir and
// log; render stays valid until kirari_backend_destroy. refusal is only valid during the call: the backend
// does not keep its address.
struct BackendInit {
  const GpuDevice* render = nullptr;  // render device: the backend binds to it or refuses
  std::filesystem::path cache_dir;    // built artifacts (engines, tuned SPIR-V)
  BackendLog log;                     // called from any backend thread; empty: nothing is written
  // --profile-dispatches (trial option): GPU time and number of dispatches per shader of the networks, logged
  // when a network is unloaded. Read by the Vulkan backend; no effect elsewhere.
  bool profile_dispatches = false;
  // The trial options, off by default, for measurement: one bit per trial (kTrial…). One more trial takes a
  // bit, without raising kBackendAbi.
  std::uint32_t trials = 0;
  // "Check kernels" (Video > General > Advanced, --no-kernel-check). The Vulkan backend compares each chosen
  // layer with its direct kernel and runs the end-to-end gate at build time; unchecked, it does not, and
  // interpolation and TemporalFix keep float sums only; SPAN keeps coopmat_acc16 (tune/autotune.h,
  // TunerOptions::verify).
  bool kernel_check = true;
  // Filled when kirari_backend_create returns nullptr: AbiMismatch, DeviceMismatch, LibraryUnavailable…;
  // nullptr if the caller does not want it.
  Refusal* refusal = nullptr;
};

// What the backend can do on the chosen device.
struct BackendCaps {
  std::string name;  // "cuda", "vulkan"
  std::string device_name;
  std::string driver_version;
  // The native FP16 SPAN through our kernels (".span8" package with the fp16 flag; f32 sums at the Quality
  // level): sm 7.5 to 12.0 (SpanFp8Net::supported_fp16_device), judged on the card at load time.
  bool span_fp16_cutlass = false;
  // RIFE cut into small networks joined by glue kernels (kernels/spec/rife_fused.h).
  bool rife_fused = false;
  // DistilDRBA cut into four small networks joined by glue kernels (kernels/spec/drba_fused.h).
  bool drba_fused = false;
  // GMFSS Fortuna Union: KernelOps::gmfss_frames, an engine that builds its two graphs (GMFlow and its
  // transformers), and the splats between them, by KernelOps::soft_splat_fill or in the second one.
  bool gmfss = false;
  // Lanes that really overlap on the device (gpu/lanes.h); 1: use_lane changes nothing.
  int lanes = 1;
  // Intermediate frames written directly into the slot (KernelOps::warp_blend_ring…).
  bool ring_targets = false;
  // RGB10A2 UNORM slots imported and written (store_ring); otherwise RGBA16 only.
  bool ring_rgb10a2 = false;
  // KernelOps::write_yuv: a frame written in YUV into the encoder's CUDA memory, on the primary context of
  // the render device (the one NVENC uses).
  bool yuv_targets = false;
};

// An ONNX model as shipped, identified by its hash.
struct ModelSpec {
  std::string id;  // "2x_AnimeJaNai_HD_V3_Compact", "rife-4.25"…
  std::filesystem::path onnx_path;
  std::string sha256;  // of the ONNX file
  TensorType precision = TensorType::F16;
};

// Input shapes to build the engine for (min, opt, max), NCHW.
struct ShapeSet {
  Shape min;
  Shape opt;
  Shape max;
};

// Progress report of a build, called from the preparer thread. stop asks for an abort: build() then returns
// Refusal Cancelled as soon as it can.
struct Progress {
  std::function<void(float fraction, const std::string& stage)> report;
  std::stop_token stop;
};

// A precision loss accepted for speed (Vulkan: float16 sums or float16 transforms kept by the autotuner,
// within the limit of the fidelity gate; a float32 network computed in float16). The player shows it on
// screen; the log is not enough. layers = 0 and no half_storage: nothing to say. Values that were not
// measured are said to be so: a loss not judged against the float computation, a gain taken from the
// autotuner's cache.
struct PrecisionNotice {
  std::uint32_t layers = 0;
  bool loss_measured = false;
  float loss_db = 0.0F;  // PSNR of the kept choices against the float computation
  bool gain_measured = false;
  float gain_percent = 0.0F;  // speed gained on the measured layers, against float sums
  // The gain comes from the preset table (tune/presets.h): the ranks recorded on the table's card, not timed
  // on this one.
  bool gain_from_table = false;
  // A float32 network (its file) whose activations and Conv weights are computed in float16 (ArtCNN,
  // net/build.cpp): neither the loss against float32 nor the gain is measured.
  bool half_storage = false;
  friend bool operator==(const PrecisionNotice&, const PrecisionNotice&) = default;
};

// What an engine works for, its name in the GPU profile (GpuStageSummary). Its lane does not say it: a chain
// that keeps a single lane loads them all on the upscaling one.
enum class EngineRole : std::uint8_t { Upscale, TemporalFix, Interpolation };

// Serialized result of a build (engine, tuned SPIR-V…), cached.
struct Artifact {
  std::string cache_key;
  std::filesystem::path path;
  // True when the engine comes from the cache, not from this build: its duration is not that of a build
  // (build_history.h).
  bool reused = false;
  PrecisionNotice reduced;                // empty outside the Vulkan fallback
  EngineRole role = EngineRole::Upscale;  // set by who loads it
};

// Engine loaded and ready to receive enqueue(). Owned by a Program. Its code lives in the backend library: it
// is destroyed before the Backend that loaded it, so before kirari_backend_destroy and the unloading of the
// library.
class Engine {
 public:
  virtual ~Engine() = default;
  virtual std::span<const std::string> input_names() const = 0;
  virtual std::span<const std::string> output_names() const = 0;
  // The next call takes the same input tensors as the previous one, of which only the time planes changed
  // (rife_time): an engine that keeps the work on the frames of the previous call skips it (a window prepared
  // once, one call per instant). No effect on the others.
  virtual void next_times_only() {}
  // The frames of the next call are those of the previous one on this engine, unchanged, but the first, which
  // leaves, and the last, which is new: the next pair of the same shot, or DistilDRBA's three frames one
  // further. An engine that keeps their encodings only encodes the last one. No effect on the others.
  virtual void next_pair_follows() {}
  // A is the B of the last GMFSS pass and the player still holds its output tensors. True: the engine reuses
  // the features, which the player can bind to the same tensors.
  virtual bool next_gmfss_pair(bool /*follows*/) { return false; }
  // The instant of the next calls to a GMFSS fusion, in [0, 1]. False: the engine reads it as an input, with
  // the images and the features already pushed there (KernelOps::soft_splat_fill).
  virtual bool next_instant(float /*t*/) { return false; }
  // Moving tiles (kernels/spec/span_tiles.h): the engine's tile grid at its size; tile_w zero for an engine
  // that can only compute the whole frame.
  virtual kernels::SpanTileGrid span_tile_grid() const { return {}; }
  // The next call (enqueue, or enqueue_ring with an output) computes only the non-zero tiles of core
  // (span_tile_grid().count() bytes) and writes outputs[0] only there. Before that, if previous is not null
  // and is not outputs[0], outputs[0] receives previous shifted by (shift_x, shift_y) input pixels (multiples
  // of the grid steps); previous null: outputs[0] already holds the previous output, without a shift. False:
  // the engine will not do it, the next call computes the whole frame. Only once: the call after that is
  // whole. An empty core cancels a request that no call took (call refused before the engine).
  virtual bool next_span_tiles(std::span<const std::uint8_t> /*core*/, int /*shift_x*/, int /*shift_y*/,
                               const Tensor* /*previous*/) {
    return false;
  }
};

// Synchronization point on the backend queue.
struct Fence {
  std::uintptr_t handle = 0;  // CUevent, VkSemaphore timeline…
  std::uint64_t value = 0;
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual BackendCaps capabilities() const = 0;
  virtual std::expected<Artifact, Refusal> build(const ModelSpec& model, const ShapeSet& shapes,
                                                 Progress& progress) = 0;
  virtual std::expected<std::unique_ptr<Engine>, Refusal> load(const Artifact& artifact) = 0;
  // New tensor on the device; a zero or negative dimension or a total that overflows is refused
  // (ShapeInvalid), and so is a type the backend cannot hold (FormatUnsupported).
  virtual std::expected<std::unique_ptr<TensorBuffer>, Refusal> alloc_tensor(TensorType type,
                                                                             const Shape& shape) = 0;
  // Chain kernels on this backend's tensors, alive as long as it is; nullptr for a backend that only builds
  // and runs engines (prepare).
  virtual KernelOps* kernels() = 0;
  // The three queue calls return the API error (a kernel launch, cuEventRecord, vkQueueSubmit, device loss…)
  // as a named refusal that cites the call, never silently.
  virtual std::expected<void, Refusal> enqueue(Engine& engine, std::span<const Tensor> inputs,
                                               std::span<Tensor> outputs) = 0;
  virtual std::expected<Fence, Refusal> signal() = 0;
  virtual std::expected<void, Refusal> wait(const Fence& fence) = 0;  // GPU side
  // The lane of the next calls, a state of the backend used by one thread at a time (gpu/lanes.h): load()
  // places an engine's activations there, enqueue() and the kernels are queued on its queue. Dependencies
  // between lanes are the backend's business; signal() follows the work of all of them. A single-lane backend
  // ignores it.
  virtual void use_lane(Lane /*lane*/) {}
  // Waits on the host for the end of all the work queued on each lane: to call before destroying the engines
  // and the buffers it still reads. A backend whose destructions already wait for their queue ignores it.
  virtual void drain() {}
  // enqueue, then the frame of outputs[0] into the slot of target, with the write_ring protocol (wait on
  // wait_value, signal signal_value). A backend that can write the slot from the engine itself (the native
  // SPAN of the CUDA backend) does so without a separate write. outputs[0] is written too; empty, only the
  // slot is, by the engines that can: the others refuse (FormatUnsupported, InputMismatch).
  virtual std::expected<void, Refusal> enqueue_ring(Engine& engine, std::span<const Tensor> inputs,
                                                    std::span<Tensor> outputs, const RingTarget& target) {
    if (outputs.empty() || target.slot == nullptr)
      return std::unexpected(Refusal{RefusalCode::InputMismatch, "enqueue_ring: output or slot missing"});
    KernelOps* ops = kernels();
    if (ops == nullptr)
      return std::unexpected(
          Refusal{RefusalCode::FormatUnsupported, "enqueue_ring: backend without kernels"});
    if (auto ok = enqueue(engine, inputs, outputs); !ok) return ok;
    return ops->write_ring(outputs[0], *target.slot, target.sync);
  }
};

// Binary fingerprint of the boundary: 64-bit FNV-1a over a sequence of numbers.
constexpr std::uint64_t layout_fingerprint(std::initializer_list<std::uint64_t> values) {
  std::uint64_t hash = 0xCBF2'9CE4'8422'2325ULL;
  for (const std::uint64_t value : values) {
    for (unsigned byte = 0; byte < 8; ++byte) {
      hash ^= (value >> (8U * byte)) & 0xFFU;
      hash *= 0x0000'0100'0000'01B3ULL;
    }
  }
  return hash;
}

// Size and alignment of each type, in order: what fixes their memory layout.
template <class... T>
constexpr std::uint64_t shape_fingerprint() {
  return layout_fingerprint({((std::uint64_t{sizeof(T)} << 16U) | std::uint64_t{alignof(T)})...});
}

// The standard library and what changes its layout: libstdc++ and its std::string ABI, libc++ and its ABI
// number, the MSVC STL, its debug iterators and its CRT (/MD or /MT: two different heaps).
#if defined(_LIBCPP_VERSION)
inline constexpr std::uint64_t kStdLibrary = 0x200'0000 + _LIBCPP_ABI_VERSION;
#elif defined(__GLIBCXX__)
inline constexpr std::uint64_t kStdLibrary = 0x100'0000 + _GLIBCXX_USE_CXX11_ABI;
#elif defined(_MSVC_STL_VERSION)
#if defined(_DLL)
inline constexpr std::uint64_t kStdLibrary = 0x300'0100 + _ITERATOR_DEBUG_LEVEL;
#else
inline constexpr std::uint64_t kStdLibrary = 0x300'0000 + _ITERATOR_DEBUG_LEVEL;
#endif
#else
inline constexpr std::uint64_t kStdLibrary = 0;
#endif

// Fingerprint of everything that crosses the boundary. kBackendAbi dates the contract; the fingerprint
// betrays what kBackendAbi lets through: a library built against other headers without a version change, or
// with another standard library. KIRARI_BOUNDARY_HASH: the text of the boundary headers
// (cmake/BoundaryHash.cmake), in the header the configuration writes for kirari::gpu. It sees what the sizes
// do not: the order of the virtuals, a changed signature. A tool outside the player can set it itself.
#if !defined(KIRARI_BOUNDARY_HASH) && __has_include("gpu/boundary_hash.h")
#include "gpu/boundary_hash.h"
#endif
#ifndef KIRARI_BOUNDARY_HASH
#error "KIRARI_BOUNDARY_HASH missing: link kirari::gpu"
#endif
inline constexpr std::uint64_t kBoundaryHash = KIRARI_BOUNDARY_HASH;

inline constexpr std::uint64_t kBackendLayout = layout_fingerprint({
    static_cast<std::uint64_t>(kBackendAbi),
    kBoundaryHash,
    kStdLibrary,
    sizeof(void*),
    shape_fingerprint<std::string, std::vector<std::string>, std::filesystem::path, std::function<void()>,
                      std::shared_ptr<const FrameData>, std::unique_ptr<Engine>, std::stop_token>(),
    shape_fingerprint<Refusal, std::expected<void, Refusal>, std::expected<Tensor, Refusal>,
                      std::expected<Artifact, Refusal>, std::expected<std::unique_ptr<Engine>, Refusal>,
                      std::expected<std::unique_ptr<TensorBuffer>, Refusal>, std::expected<Fence, Refusal>>(),
    shape_fingerprint<GpuDevice, VulkanDevice, QueueFamily, BackendInit, BackendCaps, ModelSpec, ShapeSet,
                      Progress, Artifact, Fence, Tensor, Shape>(),
    shape_fingerprint<DecodedFrame, ColorInfo, HdrMetadata, VulkanImageAccess,
                      std::expected<VulkanImageAccess, Refusal>>(),
    shape_fingerprint<IngestSpec, Motion, RingWrite, PairScores, RingSlotDesc, ExportedHandle, RingTarget,
                      YuvTarget>(),
    shape_fingerprint<kernels::SpanTileGrid>(),
    // What KernelOps returns to the player: the grade statistics and the device memory.
    shape_fingerprint<kernels::FrameStats, std::optional<kernels::FrameStats>,
                      std::expected<std::optional<kernels::FrameStats>, Refusal>, KernelOps::DeviceMemory,
                      GpuStageSummary, std::vector<GpuStageSummary>>(),
});

// What the loader checks before kirari_backend_create, with kirari_backend_abi() and kirari_backend_layout()
// read from the library. Refusal: AbiMismatch, which cites the values.
inline std::expected<void, Refusal> check_backend_abi(int abi, std::uint64_t layout) {
  if (abi != kBackendAbi) {
    return std::unexpected(
        Refusal{RefusalCode::AbiMismatch,
                std::format("backend interface {}, the player expects {}", abi, kBackendAbi)});
  }
  if (layout != kBackendLayout) {
    return std::unexpected(Refusal{
        RefusalCode::AbiMismatch,
        std::format("binary fingerprint {:016x}, the player expects {:016x}: different headers or standard "
                    "library",
                    layout, kBackendLayout)});
  }
  return {};
}

}  // namespace kirari::gpu

// Entry points exported by each backend library, all noexcept: under MSVC, an exception leaving an extern "C"
// function is undefined behaviour for the caller. The loader first reads kirari_backend_abi() and
// kirari_backend_layout() (check_backend_abi): another version or another fingerprint is refused
// (AbiMismatch) before passing a BackendInit whose shape could differ. kirari_backend_create returns nullptr
// if abi differs from kBackendAbi, if init is null or if the device does not fit, and says why in
// init->refusal. kirari_backend_destroy comes after the destruction of every Engine and TensorBuffer of the
// backend.
//
// The declarations carry the export of their definitions: MSVC refuses a __declspec(dllexport) definition of
// a function declared without it (C2375). In the player, which neither defines nor calls them (dlsym), they
// produce nothing.
#if defined(_WIN32)
#define KIRARI_BACKEND_EXPORT __declspec(dllexport)
#else
#define KIRARI_BACKEND_EXPORT __attribute__((visibility("default")))
#endif
extern "C" KIRARI_BACKEND_EXPORT int kirari_backend_abi() noexcept;               // kBackendAbi
extern "C" KIRARI_BACKEND_EXPORT std::uint64_t kirari_backend_layout() noexcept;  // kBackendLayout
extern "C" KIRARI_BACKEND_EXPORT kirari::gpu::Backend* kirari_backend_create(
    int abi, const kirari::gpu::BackendInit* init) noexcept;
extern "C" KIRARI_BACKEND_EXPORT void kirari_backend_destroy(kirari::gpu::Backend* backend) noexcept;

namespace kirari::gpu {

// Types of the entry points, for the addresses read by dlsym or GetProcAddress.
using BackendAbiFn = decltype(&kirari_backend_abi);
using BackendLayoutFn = decltype(&kirari_backend_layout);
using BackendCreateFn = decltype(&kirari_backend_create);
using BackendDestroyFn = decltype(&kirari_backend_destroy);

}  // namespace kirari::gpu
