// CUDA backend (gpu/backend.h): the native kernels of the networks (nets/), run on the non-blocking CUDA
// streams of the primary context of the render RTX, one per compute lane (gpu/lanes.h), and the chain
// kernels: ingestion of NVDEC or software-decoded frames (slice_kernels.h), motion, measurements, and the
// write of the ring imported from Vulkan.
//
// Loaded at run time: the player starts without CUDA.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/kernel_ops.h"
#include "gpu/lanes.h"
#include "gpu/nvidia/io/host_upload.h"
#include "gpu/nvidia/io/ring_slot.h"
#include "gpu/nvidia/kernels/conv/sums.h"
#include "gpu/nvidia/sched/gpu_timing.h"

namespace kirari::gpu::cuda {

class SharedActivations;

// "1×11×1088×1920", or "min …, opt …, max …" when the three differ: the requested shape, in build refusals.
std::string shape_text(const ShapeSet& shapes);
class SpanFp8Engine;
class ArtcnnEngine;
class RifeFusedEngine;
class DrbaFusedEngine;
class GmfssFusedEngine;
class GmfssPairEngine;
struct IngestParams;
struct WarpBlendParams;

class CudaBackend final : public Backend, public KernelOps {
 public:
  static std::expected<std::unique_ptr<CudaBackend>, Refusal> create(const BackendInit& init);
  ~CudaBackend() override;
  CudaBackend(const CudaBackend&) = delete;
  CudaBackend& operator=(const CudaBackend&) = delete;

  // Backend
  BackendCaps capabilities() const override;
  DeviceMatch match(const DeviceUuid& render_device) const override;
  std::expected<Artifact, Refusal> build(const ModelSpec& model, const ShapeSet& shapes,
                                         Progress& progress) override;
  std::expected<std::unique_ptr<Engine>, Refusal> load(const Artifact& artifact) override;
  std::expected<std::unique_ptr<TensorBuffer>, Refusal> alloc_tensor(TensorType type,
                                                                     const Shape& shape) override;
  KernelOps* kernels() override { return this; }
  std::expected<void, Refusal> enqueue(Engine& engine, std::span<const Tensor> inputs,
                                       std::span<Tensor> outputs) override;
  std::expected<Fence, Refusal> signal() override;
  std::expected<void, Refusal> wait(const Fence& fence) override;
  void use_lane(Lane lane) override;  // lanes.cpp
  void drain() override;              // lanes.cpp
  // A SpanFp8Engine writes the slot from the epilogue of to_pixel (nets/span/backend.cpp); any other engine
  // takes the common path (enqueue then write_ring).
  std::expected<void, Refusal> enqueue_ring(Engine& engine, std::span<const Tensor> inputs,
                                            std::span<Tensor> outputs, const RingTarget& target) override;

  // KernelOps: ingest and write_ring; the other chain kernels are refused here.
  std::expected<void, Refusal> ingest(const DecodedFrame& frame, const IngestSpec& spec,
                                      const Tensor& rgb) override;
  std::expected<void, Refusal> resample(const Tensor& in, kernels::Filter filter, const Tensor& out) override;
  std::expected<void, Refusal> rife_crop(const Tensor& padded, const Tensor& out) override;
  std::expected<void, Refusal> warp_blend(const Tensor& a, const Tensor& b, const Motion& motion, float t,
                                          const Tensor& out) override;
  std::expected<void, Refusal> write_ring(const Tensor& rgb, const RingSlotDesc& slot,
                                          const RingWrite& sync) override;
  // The kernel verdict (io/kernel_ops.cpp): host copies of a dense tensor, on the current lane.
  std::expected<void, Refusal> write_tensor(const Tensor& tensor, std::span<const std::byte> bytes) override;
  std::expected<void, Refusal> read_tensor(const Tensor& tensor, std::span<std::byte> bytes) override;
  // The grade before the warp: an RGBA16 slot read back into an FP16 RGB tensor.
  std::expected<void, Refusal> read_ring(const RingSlotDesc& slot, const RingWrite& sync,
                                         const Tensor& rgb) override;
  // RIFE input and measurements of a pair (nets/rife/backend.cpp).
  std::expected<void, Refusal> rife_input(const Tensor& a, const Tensor& b, float t,
                                          const Tensor& input) override;
  std::expected<void, Refusal> rife_time(const Tensor& input, float t) override;
  std::expected<void, Refusal> rife_pair(const Tensor& a, const Tensor& b, float t,
                                         const Tensor& input) override;
  std::expected<PairScores, Refusal> scores_now(const Tensor& a, const Tensor& b) override;
  std::expected<std::uint64_t, Refusal> scores_start(const Tensor& a, const Tensor& b) override;
  std::expected<PairScores, Refusal> scores_take(std::uint64_t ticket) override;
  bool debands_on_ingest() const override { return true; }
  std::optional<DeviceMemory> device_memory() override;
  std::expected<float, Refusal> flow_max_now(const Motion& motion) override;
  std::expected<std::uint64_t, Refusal> flow_max_start(const Motion& motion) override;
  std::expected<float, Refusal> flow_max_take(std::uint64_t ticket) override;
  // GMFSS Fortuna Union (nets/gmfss/backend.cpp): input of the "pair" graph and softmax splatting.
  std::expected<void, Refusal> gmfss_frames(const Tensor& a, const Tensor& b, const Tensor& frames) override;
  std::expected<void, Refusal> soft_splat_fill(std::span<const KernelOps::SplatJob> jobs, const Tensor& time,
                                               float t) override;
  std::expected<void, Refusal> gmfss_fuse_splats(Engine& fusion, std::span<const SplatJob> jobs,
                                                 const Tensor& time, float t, std::span<const Tensor> inputs,
                                                 std::span<Tensor> outputs) override;
  // The analysis of a frame for the grade (io/stats.cpp), read back without waiting.
  std::expected<std::uint64_t, Refusal> frame_stats_start(const Tensor& rgb,
                                                          kernels::FrameTransfer transfer) override;
  std::expected<std::optional<kernels::FrameStats>, Refusal> frame_stats_take(std::uint64_t ticket) override;
  std::expected<void, Refusal> warp_blend_poses(const Tensor& a, const Tensor& b, const Motion& motion,
                                                const Motion* previous, float t, const Tensor& out) override;
  // The same, directly into the slot (BackendCaps::ring_targets).
  std::expected<void, Refusal> warp_blend_ring(const Tensor& a, const Tensor& b, const Motion& motion,
                                               float t, const RingTarget& ring) override;
  std::expected<void, Refusal> warp_blend_poses_ring(const Tensor& a, const Tensor& b, const Motion& motion,
                                                     const Motion* previous, float t,
                                                     const RingTarget& ring) override;
  // Export through a CUDA sink (io/export.cpp): RGB → NV12 or P010 into the encoder's frame.
  std::expected<void, Refusal> write_yuv(const Tensor& rgb, const YuvTarget& target) override;
  // io/export.cpp: each lane polled with cudaStreamQuery; the export signals in a registered page
  // (cudaHostRegister), written by cuStreamWriteValue64 behind the kernels.
  std::expected<void, Refusal> health() override;
  std::vector<GpuStageSummary> gpu_profile() override;
  bool map_fences(std::span<std::byte> block) override;
  void unmap_fences(std::span<std::byte> block) override;

 private:
  // A decoded frame held until the end of its ingestion on the GPU: FFmpeg rewrites it as soon as it returns
  // to its pool.
  struct Held {
    std::shared_ptr<const FrameData> data;
    cudaEvent_t done = nullptr;
    std::uint64_t sequence = 0;  // the order of taking: the smallest is the oldest
  };
  // Two pairs in flight on the lanes, plus the frame read ahead.
  static constexpr auto kHeldFrames = static_cast<std::size_t>(kMaxIngestHeldFrames);
  static constexpr std::size_t kFences = 16;
  // Events per lane, placed in turn after each operation (lanes.cpp).
  static constexpr std::size_t kLaneMarks = 64;
  // Below this memory, a single lane and a single activation area: the 6 GB mobile RTX 4050 does not pay for
  // the extra area (an 8 GB card, which reports a little less, keeps the lanes).
  static constexpr std::size_t kLaneMemory = std::size_t{15} << 29;  // 7.5 GiB
 public:
  // And below this free memory when the backend opens: an 8 GB card under Windows with the desktop and a
  // browser has 6 to 7; below that (a game, another player), the second area would overflow. Measurement (RTX
  // 4070 Ti, Linux, TFix + SPAN + RIFE 4.25 to 3840×2160): the chain takes 3.7 GiB after opening on one lane,
  // the second area 312 MiB with RIFE, 60 with DistilDRBA; 4.4 GiB leave a 400 MiB margin.
  static constexpr std::size_t kLaneFreeMemory = std::size_t{4506} << 20;
  // The compute lanes for this total and free memory (create_lanes); pure, for the tests.
  static constexpr int lane_count(std::size_t total, std::size_t free) {
    return total >= kLaneMemory && free >= kLaneFreeMemory ? static_cast<int>(kLanes) : 1;
  }

 private:
  CudaBackend() = default;
  std::expected<void, Refusal> bind() const;  // the current device is per thread
  // rife_input, and rife_pair without the grid (nets/rife/backend.cpp).
  std::expected<void, Refusal> fill_rife(const Tensor& a, const Tensor& b, float t, const Tensor& input,
                                         bool mesh, const char* op);
  // Lanes (lanes.cpp). Before an operation of the current lane that reads reads and writes writes (addresses:
  // tensors, activation area, engine, sums): the event of the lane's previous operation placed, the waits on
  // the other lanes queued. Nothing with a single lane: the queue order is enough.
  std::expected<void, Refusal> order(std::initializer_list<std::uintptr_t> reads,
                                     std::initializer_list<std::uintptr_t> writes);
  std::expected<void, Refusal> order(std::span<const std::uintptr_t> reads,
                                     std::span<const std::uintptr_t> writes);
  // order for an engine (integer, fused, FP8): it reads its inputs, writes its outputs, the lane's activation
  // area and its own context. No allocation per frame: order_reads_ and order_writes_ keep their capacity.
  std::expected<void, Refusal> order_engine(const void* engine, std::span<const Tensor> inputs,
                                            std::span<const Tensor> outputs);
  std::vector<std::uintptr_t> order_reads_;
  std::vector<std::uintptr_t> order_writes_;
  // The current lane follows all the work already queued on the others.
  std::expected<void, Refusal> join();
  std::expected<void, Refusal> apply(const LaneHazards::Op& op);
  std::expected<void, Refusal> record(std::size_t lane);  // the pending event of lane
  std::expected<void, Refusal> create_lanes();
  std::expected<void, Refusal> create_events();
  void destroy_lanes();         // and gives back to the driver what the CUDA pool no longer lends
  bool any_lane() const;        // at least one queue created, even by an interrupted creation
  void log_profile() noexcept;  // the session's GPU profile to the log
  void release_arenas();        // the activation areas given back to the pool before it is trimmed
  // Host wait on an event: polled for a few hundred µs first, then waited on (a context in blocking wait
  // wakes the thread 50 to 200 µs after the event).
  static std::expected<void, Refusal> wait_event(cudaEvent_t event);
  // The activation area of the current lane: upscaling has its own, interpolation and measurement the other;
  // only one with a single lane.
  const std::shared_ptr<SharedActivations>& arena();
  // The native SPAN (nets/span/backend.cpp): a ".span8" package instead of the ONNX, in FP16 in the player.
  std::expected<Artifact, Refusal> build_span_fp8(const ModelSpec& model, const ShapeSet& shapes);
  std::expected<std::unique_ptr<Engine>, Refusal> load_span_fp8(const Artifact& artifact);
  // ring not null: network body, wait for the slot, tail that also writes its surface, signal.
  std::expected<void, Refusal> enqueue_span_fp8(SpanFp8Engine& engine, std::span<const Tensor> inputs,
                                                std::span<Tensor> outputs, const RingTarget* ring = nullptr);
  // Native packages and manifests of the cut networks; nothing for an ordinary ONNX.
  std::optional<std::expected<Artifact, Refusal>> build_special(const ModelSpec& model,
                                                                const ShapeSet& shapes, Progress& progress);
  // Native ArtCNN (nets/artcnn/backend.cpp): the ".artcnn" copy of the ONNX.
  std::expected<Artifact, Refusal> build_artcnn(const ModelSpec& model, const ShapeSet& shapes);
  std::expected<std::unique_ptr<Engine>, Refusal> load_artcnn(const Artifact& artifact);
  std::expected<void, Refusal> enqueue_artcnn(ArtcnnEngine& engine, std::span<const Tensor> inputs,
                                              std::span<Tensor> outputs);
  // Fused RIFE (nets/rife/backend.cpp): a ".rifefused" manifest instead of the ONNX, through the native
  // kernels.
  std::expected<Artifact, Refusal> build_rife_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_rife_cuda(const Artifact& artifact);
  static constexpr std::string_view kRifeCudaArtifact = "rife-cuda:";
  std::expected<void, Refusal> enqueue_rife_fused(RifeFusedEngine& engine, std::span<const Tensor> inputs,
                                                  std::span<Tensor> outputs);
  // Fused DistilDRBA (nets/drba/backend.cpp): a ".drbafused" manifest instead of the ONNX, through the native
  // kernels.
  std::expected<Artifact, Refusal> build_drba_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress) const;
  std::expected<std::unique_ptr<Engine>, Refusal> load_drba_fused(const Artifact& artifact);
  std::expected<void, Refusal> enqueue_drba_fused(DrbaFusedEngine& engine, std::span<const Tensor> inputs,
                                                  std::span<Tensor> outputs);
  // TemporalFix cut into pieces (nets/tfix/backend.cpp): the encoder or the window, depending on the
  // manifest.
  std::expected<Artifact, Refusal> build_tfix_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_tfix_fused(const Artifact& artifact);
  std::expected<void, Refusal> enqueue_tfix_fused(Engine& engine, std::span<const Tensor> inputs,
                                                  std::span<Tensor> outputs);
  // The GMFSS fusion (nets/gmfss/backend_fused.cpp): a ".gmfssfused" manifest, through the native kernels.
  std::expected<Artifact, Refusal> build_gmfss_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                     Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_gmfss_fused(const Artifact& artifact);
  std::expected<void, Refusal> enqueue_gmfss_fused(GmfssFusedEngine& engine, std::span<const Tensor> inputs,
                                                   std::span<Tensor> outputs, bool packed_features = false);
  struct SplatDestination {
    void* pixels = nullptr;
    int pitch = 0;
  };
  std::expected<void, Refusal> soft_splat(std::span<const SplatJob> jobs, const Tensor& time, float t,
                                          std::span<const SplatDestination> direct,
                                          const GmfssFusedEngine* fusion);
  // The GMFSS pair (nets/gmfss/backend_pair.cpp): a ".gmfsspair" manifest, through the native kernels.
  std::expected<Artifact, Refusal> build_gmfss_pair(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_gmfss_pair(const Artifact& artifact);
  std::expected<void, Refusal> enqueue_gmfss_pair(GmfssPairEngine& engine, std::span<const Tensor> inputs,
                                                  std::span<Tensor> outputs);
  // The lane lane for the duration of a scope.
  class LaneScope {
   public:
    LaneScope(CudaBackend& backend, Lane lane) : backend_(backend), previous_(backend.lane_) {
      backend.use_lane(lane);
    }
    ~LaneScope() { backend_.use_lane(previous_); }
    LaneScope(const LaneScope&) = delete;
    LaneScope& operator=(const LaneScope&) = delete;

   private:
    CudaBackend& backend_;
    Lane previous_;
  };
  void log(BackendLogLevel level, std::string_view message) const;
  std::expected<void, Refusal> hold(const DecodedFrame& frame);
  // After the queued ingestion: the host frame given back to its buffer, the GPU frame held (hold).
  std::expected<void, Refusal> release_source(bool host, const DecodedFrame& frame);
  std::expected<ImportedSlot*, Refusal> slot(const RingSlotDesc& desc);
  // Write of a slot: protocol checked, lanes ordered (rgb read, scratch written if not null), slot imported,
  // wait on wait_value queued.
  std::expected<ImportedSlot*, Refusal> begin_write(const Tensor& rgb, const RingSlotDesc& desc,
                                                    const RingWrite& sync, std::uintptr_t scratch = 0);
  // bind(), then the join of the lanes when desc opens a new ring generation: before order() of any operation
  // that ends with begin_slot. desc null: bind() alone.
  std::expected<void, Refusal> bind_joined(const RingSlotDesc* desc);
  std::expected<void, Refusal> bind_joined(const RingTarget* ring) {
    return bind_joined(ring != nullptr ? ring->slot : nullptr);
  }
  // The part of begin_write specific to the slot: protocol, import, wait on wait_value. The lanes are ordered
  // by the caller.
  std::expected<ImportedSlot*, Refusal> begin_slot(const RingSlotDesc& desc, const RingWrite& sync);
  // The end of a slot write: the signal of signal_value.
  std::expected<void, Refusal> finish_slot(const ImportedSlot& slot, const RingWrite& sync);
  // resample to another size: smaller with Area, larger with Spline36 (io/kernel_ops.cpp).
  std::expected<void, Refusal> rescale(const Tensor& in, kernels::Filter filter, const Tensor& out);
  // Where a warp or a composition writes: the out tensor, or directly the ring slot.
  struct Target {
    const Tensor* out = nullptr;
    const RingTarget* ring = nullptr;
  };
  void push_launches();  // WDDM: sends the batch of launches (Windows only)
  std::expected<void, Refusal> reserve_deband(std::size_t bytes);
  // warp_blend and warp_blend_poses: the same kernel, with the set instant or not.
  struct Poses {
    bool keep = false;
    const Motion* previous = nullptr;
  };
  std::expected<void, Refusal> warp(const Tensor& a, const Tensor& b, const Motion& motion,
                                    const Poses& poses, float t, const Target& target);
  // The global motion of the pair (kernels/spec/warp_pan.h), a and b from params in FP16 planes, so before
  // pack_warp_sources: params.pan then points there.
  std::expected<void, Refusal> estimate_pan(const Tensor& a, const Tensor& b, WarpBlendParams& params);
  // The warp kernel, FP16 planes or interleaved RGB layout (packed).
  std::expected<void, Refusal> launch_warp(const WarpBlendParams& params, bool packed);
  std::expected<bool, Refusal> pack_warp_sources(const Tensor& a, const Tensor& b, const Tensor* out,
                                                 WarpBlendParams& params);
  bool can_pack_warp(const WarpBlendParams& params) const;
  std::expected<bool, Refusal> alloc_warp_pack();
  void invalidate_warp_pack(std::span<const std::uintptr_t> writes);
  // launch(surface) timed under name: null surface (object 0) to a tensor; to a slot, the wait on wait_value
  // before and the signal after, like write_ring.
  template <typename Launch>
  std::expected<void, Refusal> launch_into(const Target& target, std::string_view name, Launch&& launch) {
    const ImportedSlot* imported = nullptr;
    if (target.ring != nullptr) {
      auto begun = begin_slot(*target.ring->slot, target.ring->sync);
      if (!begun) return std::unexpected(std::move(begun.error()));
      imported = *begun;
    }
    GpuTiming& timing = stage(name);
    timing.begin(stream_);
    std::expected<void, Refusal> launched = launch(imported != nullptr ? imported->surface() : RingSurface{});
    timing.end(stream_);
    if (!launched || imported == nullptr) return launched;
    return finish_slot(*imported, target.ring->sync);
  }

  int device_ = 0;
  cudaDeviceProp properties_{};
  DeviceUuid uuid_{};
  int runtime_version_ = 0;
  int driver_version_ = 0;
  std::filesystem::path cache_dir_;
  bool packed_warp_ = false;  // RTX 4070 Ti only: the player only turns it on there (reference_card.h)
  struct PackedWarpSource {
    std::uintptr_t handle = 0;
    std::uint64_t offset = 0;
    Shape shape{};
    bool operator==(const PackedWarpSource&) const = default;
  };
  // A double allocation and a single queue, invalidated by any write or release of the source.
  void* warp_rgb_memory_ = nullptr;
  cudaStream_t warp_rgb_stream_ = nullptr;
  std::array<PackedWarpSource, 2> warp_rgb_sources_{};
  bool ordered_reductions_ =
      false;  // pair_diff and frame_stats sums in fixed order (KIRARI_AB_ORDERED_REDUCTIONS)
  bool warp_pan_once_ = false;           // pan_global once per pair (KIRARI_AB_WARP_PAN_ONCE)
  ConvSums tfix_sums_ = ConvSums::kF16;  // TemporalFix's convolutions (KIRARI_AB_TFIX_SUMS)
  bool gmflow_fast_ = true;              // fast GMFlow unless strict_precision_ (docs/engines.md)
  bool gmfss_direct_splats_ = false;     // RTX 4070 Ti only, like packed_warp_
  bool sharp1_winograd_ = true;
  BackendLog log_;
  cudaStream_t stream_ = nullptr;  // the queue of the current lane, one of streams_
 public:
  // What a tensor allocated here keeps so it can be freed without synchronizing the device: while the backend
  // lives, the release goes through free_after_lanes; afterwards, through cudaFree.
  struct TensorReleaser {
    CudaBackend* backend = nullptr;
  };
  // cudaFreeAsync on the current queue, after an event of each other lane: the memory returns to the pool
  // when all lanes have passed this point, without cudaFree (which synchronizes the device).
  void free_after_lanes(void* memory);

 private:
  // One event per lane for free_after_lanes, kept from one release to the next: a placed wait keeps the state
  // of the event at the moment it is placed.
  std::array<cudaEvent_t, kLanes> free_marks_{};
  std::shared_ptr<TensorReleaser> releaser_ = std::make_shared<TensorReleaser>(TensorReleaser{this});
  // Default pool set once: nothing is given back to the system between two frames, and no reuse through
  // internal dependencies (a lane's stream never depends on another through the pool).
  void tune_pool() const;
  std::array<cudaStream_t, kLanes> streams_{};
  std::array<std::array<cudaEvent_t, kLaneMarks>, kLanes> lane_events_{};
  std::array<std::uint64_t, kLanes> unrecorded_{};  // rank whose event is still to be placed; 0: none
  Lane lane_ = Lane::Upscale;
  int lanes_ = 1;
  // Lanes that received work, one bit per lane: with several, the final profile says that its times include
  // the overlap.
  std::uint32_t used_lanes_ = 0;
  LaneHazards hazards_;
  std::array<std::shared_ptr<SharedActivations>, 3> arenas_;  // activation areas (sched/activations.h)
  std::array<Held, kHeldFrames> held_{};
  std::uint64_t held_sequence_ = 0;
  std::array<cudaEvent_t, kFences> fences_{};
  std::uint64_t fence_count_ = 0;
  // The time of the engines by role: upscaling, interpolation, measurement; kept apart, even on a single lane
  // (--one-lane), so that the profile does not mix SPAN and RIFE.
  enum class Role : unsigned char { Upscale, Interpolation, Measure };
  static constexpr std::size_t kRoles = 3;
  std::array<std::unique_ptr<GpuTiming>, kRoles> role_timing_;
  GpuTiming& role(Role which) { return *role_timing_.at(static_cast<std::size_t>(which)); }
  // The native or FP8 SPAN in three parts (enqueue_span_fp8): body, wait for the ring slot, tail. In the
  // end-of-session profile only (log_profile): gpu_profile leaves them out, its readers sum the stages and
  // SPAN is already there, whole.
  enum class SpanPart : unsigned char { Body, SlotWait, Tail };
  static constexpr std::size_t kSpanParts = 3;
  std::array<std::unique_ptr<GpuTiming>, kSpanParts> span_parts_;
  GpuTiming& span_part(SpanPart which) { return *span_parts_.at(static_cast<std::size_t>(which)); }
  // GPU profile per stage (ingestion, measurements, RIFE, each engine, write), summed up in the log when the
  // backend is destroyed.
  std::map<std::string, std::unique_ptr<GpuTiming>, std::less<>> stages_;
  // RIFE inputs (tensor address) whose last reader engine was fused RIFE. Its kernels compute the grid and
  // read the instant at element 0 of plane 6: rife_time only writes one half-float there. A fused DistilDRBA
  // that reads the same address removes it.
  std::vector<std::uintptr_t> compact_rife_inputs_;
  void note_rife_reader(const Tensor& input, bool compact);
  // The instant planes that rife_time only wrote at element 0 (fused DistilDRBA reads the scalar there).
  // Forgotten when rife_input or rife_pair rewrite the plane, and when the buffer is freed; the oldest,
  // evicted, has its whole plane set again (rife_time).
  static constexpr std::size_t kStaleTimes = 8;
  struct StaleTime {
    std::uintptr_t key = 0;     // address of the input tensor
    std::uintptr_t handle = 0;  // its buffer, for order
    std::uint64_t plane = 0;    // its instant plane (CUdeviceptr)
    std::size_t count = 0;      // half-floats of the plane
    std::uint16_t half = 0;     // the instant, as a half-float
  };
  std::vector<StaleTime> stale_times_;
  // The frame's window in each RIFE input filled by rife_input or rife_pair: the inputs alive together (the
  // pair, its half size, the verdict's probes) stay well under this count; an evicted one falls back to the
  // whole tensor.
  static constexpr std::size_t kRifeWindows = 16;
  struct RifeWindow {
    std::uintptr_t key = 0;
    kernels::Window window;
  };
  std::vector<RifeWindow> rife_windows_;
  void forget_rife_input(std::uintptr_t key);
  GpuTiming& stage(std::string_view name);
  // The stage of a name formatted on the stack ("engine 3×1088×1920"): nothing allocated once the stage is
  // created.
  template <typename... Args>
  GpuTiming& stage_named(std::format_string<Args...> format, Args&&... args) {
    std::array<char, 128> text{};
    const auto written = std::format_to_n(text.data(), text.size(), format, std::forward<Args>(args)...);
    const auto length = static_cast<std::size_t>(std::min<std::ptrdiff_t>(written.size, text.size()));
    return stage(std::string_view(text.data(), length));
  }
  std::unique_ptr<GpuSpan> chain_span_;               // from the ingestion of a source to the end of its SPAN
  std::vector<std::unique_ptr<ImportedSlot>> slots_;  // current generation, by index
  std::uint32_t generation_ = 0;
  // Placed at a generation change on the lane that writes the ring: the host waits for it before releasing
  // the imports of the old one.
  cudaEvent_t retired_done_ = nullptr;
  // Measurements read back by the host (scores_start, flow_max_start): on the GPU, then copied into pinned
  // host memory; kPendingReadbacks slots in turn, each with the event that follows its copy, the only one the
  // read-back waits for.
  struct PairSums {
    double total = 0.0;
    unsigned int worst = 0;
  };
  struct PairRead {
    PairSums* device = nullptr;
    PairSums* host = nullptr;
    cudaEvent_t done = nullptr;
    std::uint64_t ticket = 0;
    double area = 0.0;      // RIFE filled area
    float levels = 219.0F;  // luma pitch of the source at measurement time
    // The difference of each block (PairScores::blocks): room blocks taken; count and blocks_x those of the
    // last measurement, count zero if the space was refused (the measurement is done without it).
    unsigned int* blocks_device = nullptr;
    unsigned int* blocks_host = nullptr;
    std::size_t blocks_room = 0;
    std::size_t blocks_count = 0;
    std::uint32_t blocks_x = 0;
    // The sum of each block (KIRARI_AB_ORDERED_REDUCTIONS): partials_room blocks taken, zero if refused (the
    // measurement then falls back to atomics).
    float* partials_device = nullptr;
    std::size_t partials_room = 0;
  };
  struct FlowRead {
    unsigned int* device = nullptr;  // histogram of displacements (kernels::kFlowBins bins)
    unsigned int* host = nullptr;
    cudaEvent_t done = nullptr;
    std::uint64_t ticket = 0;
    std::uint64_t points = 0;  // points counted
  };
  struct StatsRead {
    void* device = nullptr;  // kernels::FrameCounts
    void* host = nullptr;
    cudaEvent_t done = nullptr;
    std::uint64_t ticket = 0;
  };
  // One more slot, the last, for scores_now alone: it takes the place of no ticket.
  std::array<PairRead, kPendingReadbacks + 1> pair_reads_{};
  std::array<FlowRead, kPendingReadbacks> flow_reads_{};
  std::array<StatsRead, kPendingReadbacks> stats_reads_{};
  std::uint64_t pair_tickets_ = 0;  // last tickets launched, per kind
  std::uint64_t flow_tickets_ = 0;
  std::uint64_t stats_tickets_ = 0;
  // The pair measurement launched in slot, then read back (host wait on this measurement only).
  std::expected<void, Refusal> pair_launch(PairRead& slot, const Tensor& a, const Tensor& b);
  static void reserve_blocks(PairRead& slot, std::size_t count);
  static float* reserve_partials(PairRead& slot, std::size_t count);
  std::expected<PairScores, Refusal> pair_read(const PairRead& slot);
  // Filtered rows of the ingestion with a stretched filter (slice_kernels.h, IngestParams::rows).
  float* ingest_rows_ = nullptr;
  // FP32 sums or softmax splatting indices, ordered between lanes by the same key.
  float* splat_sums_ = nullptr;
  bool splat_index_oom_ = false;
  std::size_t splat_bytes_ = 0;
  cudaError_t reserve_splat_sums(std::size_t bytes);
  std::expected<bool, Refusal> choose_splat_sums(std::size_t sums_bytes, std::size_t indexed_bytes);
  float* pan_estimate_ = nullptr;  // global motion of the pair of the current warp (4 floats)
  // The frames whose estimate pan_estimate_ holds (KIRARI_AB_WARP_PAN_ONCE): pan_global only reads them.
  // Forgotten as soon as one of them is written or freed (invalidate_warp_pack), like the RGB layout of the
  // warp; the queue is part of it, since the estimate is only ordered on its own.
  struct PanSource {
    PackedWarpSource a, b;
    cudaStream_t stream = nullptr;
    bool operator==(const PanSource&) const = default;
  };
  PanSource pan_source_{};
  // Instant of the poses from the flow (kPoseField): the field of a warp, pose_field_points_ floats.
  bool pose_field_on_ = false;
  // "Speed over precision" unchecked (kStrictPrecision): the f32 sums where the native kernels offer them,
  // DistilDRBA's dedicated tail and fast GMFlow's f16 sums turned off.
  bool strict_precision_ = false;
  float* pose_field_ = nullptr;
  std::size_t pose_field_points_ = 0;
  std::size_t ingest_rows_size_ = 0;
  // Frame ingested before its debanding (ingest with IngestSpec::deband), at the size of the largest view.
  void* deband_out_ = nullptr;
  std::size_t deband_out_size_ = 0;
  // Uploads of the software-decoded frames (host_upload.h), created at the first one.
  std::unique_ptr<HostUploads> uploads_;
  // Ingestion: the chroma upsampling tables for a size, a layout, a siting and a filter, in device memory,
  // and the rows of the horizontal pass in 4:2:0 (slice_kernels.h, IngestParams); redone on a change
  // (ingest_chroma.cpp).
  struct ChromaTables {
    int width = 0;
    int height = 0;
    int layout = -1;
    kernels::Siting siting = kernels::Siting::Left;
    kernels::Filter filter = kernels::Filter::Spline36;
    int* x_start = nullptr;
    float* x_weights = nullptr;
    int x_taps = 0;
    int* y_start = nullptr;
    float* y_weights = nullptr;
    int y_taps = 0;
    float* rows = nullptr;
    float* full = nullptr;  // the vertical pass ahead of the debanding (chroma_full)
  };
  ChromaTables chroma_;
  // Sets in params the chroma layout (layout, slice_kernels.h) and its tables, params.width, params.height
  // and params.deband already set; refuses a filter that does not upsample (Area only downscales).
  std::expected<void, Refusal> chroma_tables(IngestParams& params, int layout, kernels::Siting siting,
                                             kernels::Filter filter);
  void release_chroma_tables(bool behind_lanes = false);  // true when reading: behind the lanes
  // The 4:2:0 chroma at the image's pixel, which only the debanding in the ingestion reads: allocated at its
  // first use, not for every 4:2:0 source (16.6 MB at 1080p, 66 MB in 4K).
  std::expected<void, Refusal> chroma_full_for_deband(IngestParams& params);
  // write_yuv: the chroma downscale tables for a size and a siting, in device memory, and the rows reduced in
  // width (export_kernels.h); redone on a change.
  struct YuvTables {
    int width = 0;
    int height = 0;
    kernels::Siting siting = kernels::Siting::Left;
    int* x_start = nullptr;
    float* x_weights = nullptr;
    int x_taps = 0;
    int* y_start = nullptr;
    float* y_weights = nullptr;
    int y_taps = 0;
    void* rows = nullptr;
  };
  YuvTables yuv_;
  // Registered signal blocks (map_fences): host address, size, address as seen from the device.
  struct MappedFences {
    std::byte* host = nullptr;
    std::size_t bytes = 0;
    std::uintptr_t device = 0;
  };
  std::vector<MappedFences> mapped_fences_;
  // The device address of done in a registered block; 0: outside any block (host callback).
  std::uintptr_t mapped_fence(const void* done) const;
  std::expected<void, Refusal> yuv_tables(int width, int height, kernels::Siting siting);
  void release_yuv_tables(bool behind_lanes = false);  // true when reading: behind the lanes
  float pair_levels_ = 219.0F;  // 8-bit luma step of the ingested source: 219 limited, 255 full
  kernels::Coefficients pair_k_ = kernels::coefficients(kernels::Matrix::Bt709);  // its matrix
};

}  // namespace kirari::gpu::cuda
