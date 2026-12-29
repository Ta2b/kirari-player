// Chain kernels (gpu/kernel_ops.h) on the vk_compute base: each call checks its tensors, then replays a
// recording made at the first pass of these same parameters (buffers, sizes, colour, image), on the backend's
// queue. Nothing is allocated per frame once the recordings are made, except for a decoded frame in host
// memory, copied into an upload buffer (software decoding, tests).
//
// A Vulkan decoded frame is read between begin_vulkan_access and end_vulkan_access: its layout and its queue
// come from the AVVkFrame, the submission waits for its value and signals the next one; its planes are copied
// on the GPU side into a buffer that the YUV kernels read. Each DecodedFrame read is kept until the end of
// its GPU read, observed without a host wait.
#pragma once

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "core/cadence.h"
#include "core/frame.h"
#include "core/inbox.h"
#include "core/ring.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"
#include "gpu/tensor.h"
#include "gpu/vulkan/backend/io/placed_input.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/backend/sched/stage_clock.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/destroyed_log.h"
#include "gpu/vulkan/compute/kernel_runner.h"
#include "gpu/vulkan/compute/kernel_types.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/spec/color.h"

namespace kirari::gpu::vk {

// The code of each operation, first word of its OpKey: two operations never share a code, otherwise their
// recordings would mix in the cache.
enum class OpCode : std::uint64_t {
  Resample = 1,
  RifeCrop = 2,
  Warp = 3,
  Ingest = 10,
  RifeInput = 40,
  ScoresStart = 41,
  FlowMaxStart = 42,
  RifeTime = 46,
  RifePair = 47,
  RifeImage = 48,
  WriteRing = 50,
  FrameStats = 51,
  ReadRing = 52,
  Deband = 53,
  GmfssFrames = 55,
  GmfssSplats = 56,
  GmfssRatios = 57,
  GmfssPoses = 58,
};
constexpr std::array kOpCodes{
    OpCode::Resample,    OpCode::RifeCrop,     OpCode::Warp,     OpCode::Ingest,      OpCode::RifeInput,
    OpCode::ScoresStart, OpCode::FlowMaxStart, OpCode::RifeTime, OpCode::RifePair,    OpCode::WriteRing,
    OpCode::FrameStats,  OpCode::ReadRing,     OpCode::Deband,   OpCode::GmfssFrames, OpCode::GmfssSplats,
    OpCode::GmfssRatios, OpCode::GmfssPoses,   OpCode::RifeImage};
static_assert(
    [] {
      for (std::size_t i = 0; i < kOpCodes.size(); ++i)
        for (std::size_t j = i + 1; j < kOpCodes.size(); ++j)
          if (kOpCodes[i] == kOpCodes[j]) return false;
      return true;
    }(),
    "two Vulkan operations share a code");

// Key of a recording: a few words that fix all of its parameters, without allocation.
struct OpKey {
  // Enough for the longest recordings (the reduced ingestion and its views), with margin.
  std::array<std::uint64_t, 256> words{};
  std::size_t size = 0;

  OpKey& add(OpCode code) { return add(static_cast<std::uint64_t>(code)); }
  OpKey& add(std::uint64_t v) {
    if (size < words.size()) words[size] = v;
    ++size;
    return *this;
  }
  bool valid() const { return size <= words.size(); }
  std::span<const std::uint64_t> used() const { return {words.data(), std::min(size, words.size())}; }
  friend bool operator==(const OpKey& a, const OpKey& b) {
    return a.size == b.size && std::ranges::equal(a.used(), b.used());
  }
};

class VulkanKernelOps final : public KernelOps {
 public:
  // What rotates in playback, or each pass is recorded again at every frame: the warps of pairs with strong
  // motion, from one of three pairs of working frames, with one motion per output, into one of the sixteen
  // slots of the deepest ring; then the other operations of a source frame.
  static constexpr std::size_t kMaxRecordings = (3 * core::kMaxInstantsPerPair * 16) + 16;
  // Recordings of the same operation that differ only in their parameter words (the instant t): while one run
  // reads its own, the next one takes another.
  static constexpr std::uint32_t kParameterSlots = 3;
  static constexpr std::size_t kStagingSlots = 3;
  // Returns of transfer buffers without use after which a buffer of another shape gives up its place: enough
  // for two alternating shapes to each keep their own.
  static constexpr std::uint64_t kStagingIdleUses = 256;
  // Host image uploads queued for the upload thread; beyond that, the GPU thread waits for its own.
  static constexpr std::size_t kUploadBound = 8;

  VulkanKernelOps(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, BackendQueue& queue,
                  bool f16_math);
  VulkanKernelOps(const VulkanKernelOps&) = delete;
  VulkanKernelOps& operator=(const VulkanKernelOps&) = delete;
  VulkanKernelOps(VulkanKernelOps&&) = delete;
  VulkanKernelOps& operator=(VulkanKernelOps&&) = delete;
  // Waits for the end of everything the queue has received, then frees retained images, views and buffers.
  ~VulkanKernelOps() override;

  std::expected<void, Refusal> ingest(const DecodedFrame& frame, const IngestSpec& spec,
                                      const Tensor& rgb) override;
  std::expected<void, Refusal> resample(const Tensor& in, kernels::Filter filter, const Tensor& out) override;
  std::expected<void, Refusal> rife_crop(const Tensor& padded, const Tensor& out) override;
  std::expected<void, Refusal> warp_blend(const Tensor& a, const Tensor& b, const Motion& motion, float t,
                                          const Tensor& out) override;
  std::expected<void, Refusal> warp_blend_poses(const Tensor& a, const Tensor& b, const Motion& motion,
                                                const Motion* previous, float t, const Tensor& out) override;
  std::expected<void, Refusal> warp_blend_ring(const Tensor& a, const Tensor& b, const Motion& motion,
                                               float t, const RingTarget& target) override;
  std::expected<void, Refusal> warp_blend_poses_ring(const Tensor& a, const Tensor& b, const Motion& motion,
                                                     const Motion* previous, float t,
                                                     const RingTarget& target) override;
  std::expected<void, Refusal> deband(const Tensor& rgb) override;
  // ingest() debands in one pass when IngestSpec::deband is set (same result as deband()).
  bool debands_on_ingest() const override { return true; }
  std::expected<void, Refusal> rife_input(const Tensor& a, const Tensor& b, float t,
                                          const Tensor& input) override;
  std::expected<void, Refusal> rife_time(const Tensor& input, float t) override;
  std::expected<void, Refusal> rife_pair(const Tensor& a, const Tensor& b, float t,
                                         const Tensor& input) override;
  // Refusal FormatUnsupported: frames in float, or whose rows PlacedInput::kColumns does not divide.
  std::expected<void, Refusal> rife_frames(const Tensor& a, const Tensor& b, float t,
                                           const Tensor& input) override;
  // The input if its images stayed where they are, null if its planes hold them (rife_input, rife_pair).
  const PlacedInput* placed(const Tensor& input);
  // An image of such an input into its planes, unless they have it already; write_whole, both, and the other
  // planes, for an engine that reads them all. Nothing to do for another input.
  std::expected<void, Refusal> write_image(const Tensor& input, unsigned image);
  std::expected<void, Refusal> write_whole(const Tensor& input);
  std::expected<PairScores, Refusal> scores_now(const Tensor& a, const Tensor& b) override;
  std::expected<std::uint64_t, Refusal> scores_start(const Tensor& a, const Tensor& b) override;
  std::expected<PairScores, Refusal> scores_take(std::uint64_t ticket) override;
  // GMFSS Fortuna Union (io/gmfss.cpp): the pair's input, and the forward splats of one instant.
  std::expected<void, Refusal> gmfss_frames(const Tensor& a, const Tensor& b, const Tensor& frames) override;
  std::expected<void, Refusal> soft_splat_fill(std::span<const SplatJob> jobs, const Tensor& time,
                                               float t) override;
  // Keep poses on GMFSS (io/gmfss_poses.cpp): the ratios of a pair, then its motions at an instant.
  std::expected<void, Refusal> gmfss_pose_ratios(const Tensor& before, const Tensor& from_a,
                                                 const Tensor& from_b, const Tensor& ratios) override;
  std::expected<void, Refusal> gmfss_pose_motions(const Tensor& ratios, std::span<const PosedMotion> motions,
                                                  float t) override;
  std::expected<std::uint64_t, Refusal> frame_stats_start(const Tensor& rgb,
                                                          kernels::FrameTransfer transfer) override;
  std::expected<std::optional<kernels::FrameStats>, Refusal> frame_stats_take(std::uint64_t ticket) override;
  std::expected<float, Refusal> flow_max_now(const Motion& motion) override;
  std::expected<std::uint64_t, Refusal> flow_max_start(const Motion& motion) override;
  std::expected<float, Refusal> flow_max_take(std::uint64_t ticket) override;
  std::expected<void, Refusal> write_ring(const Tensor& rgb, const RingSlotDesc& slot,
                                          const RingWrite& sync) override;
  std::expected<void, Refusal> read_ring(const RingSlotDesc& slot, const RingWrite& sync,
                                         const Tensor& rgb) override;
  std::expected<void, Refusal> health() override { return queue_.health(); }
  // Host copies of the kernel verdict (io/tensor_copy.cpp): wait for the end of all lanes.
  std::expected<void, Refusal> write_tensor(const Tensor& tensor, std::span<const std::byte> bytes) override;
  std::expected<void, Refusal> read_tensor(const Tensor& tensor, std::span<std::byte> bytes) override;
  // The GPU profile of playback, stage by stage (sched/stage_clock.h); empty without timestamps on the queue.
  std::vector<GpuStageSummary> gpu_profile() override;
  // The stage clock, for the engines that the backend submits; nullptr without timestamps.
  StageClock* clock() { return clock_.get(); }
  // The card's memory for the statistics, read from the driver's budget.
  std::optional<DeviceMemory> device_memory() override;

  std::size_t recordings() const { return recordings_.size(); }
  std::size_t uploads_pending() const;   // host image copies queued or in progress on the upload thread
  std::uint64_t uploads_queued() const;  // host image copies queued, since the start
  std::size_t plane_views() const { return plane_views_.size(); }           // decoded frames read in place
  std::size_t ingest_scratch() const { return ingest_scratch_.buffers(); }  // work buffers of the ingestion

 private:
  struct Cached {
    OpKey key;
    std::unique_ptr<Recording> recording;
    std::uint64_t used = 0;
  };
  // A YUV image in a device buffer, and what it takes to fill it.
  struct Staging {
    kernels::Format format = kernels::Format::Nv12;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    Buffer buffer;  // Upload for a host image, Device for a Vulkan image
    YuvLayout layout;
    std::uint64_t busy_until = 0;  // queue value after which it is free
    std::uint64_t used = 0;        // staging_uses_ at its last return
    std::uint64_t upload = 0;      // last host upload to it (uploads_queued_); busy as long as it is not done
    // The decoded frame it contains (copy memo): a following operation on the same image (reduced then full
    // ingestion, for example) reads it again without copying it again. Valid as long as the image lives (the
    // pool recycles addresses) and the buffer has not received another image.
    const FrameData* held_ptr = nullptr;
    std::weak_ptr<const FrameData> held;
  };
  // A host image to copy into an upload buffer, by the upload thread: each plane, line by line. The image is
  // held for the duration of the copy.
  struct UploadPlane {
    const std::byte* in = nullptr;
    std::size_t stride = 0;
    std::byte* out = nullptr;
    std::uint32_t pitch = 0;
    std::uint32_t row = 0;  // useful bytes per line
    std::uint32_t rows = 0;
  };
  struct Upload {
    std::shared_ptr<const FrameData> frame;
    std::array<UploadPlane, 3> planes;
    std::uint32_t count = 0;
  };
  struct Retained {
    std::shared_ptr<const FrameData> frame;
    std::uint64_t until = 0;
  };
  struct RingView {
    std::uint32_t generation = 0;
    std::uint32_t index = 0;
    std::uint64_t image = 0;
    VkImageView view = VK_NULL_HANDLE;
    std::uint64_t last_write = 0;
  };
  // A decoded frame ready to read: its YUV view in a transfer buffer (staging), or its planes read in place
  // (planes, staging SIZE_MAX), and its Vulkan access open if there is one.
  struct Source {
    YuvView view;
    std::size_t staging = 0;
    VkImage image = VK_NULL_HANDLE;
    std::uint64_t pool = 0;  // pool_generation_ of the image's pool; 0 for a host image
    std::optional<VulkanImageAccess> access;
    std::optional<YuvPlanes> planes;
  };
  // The views of the two planes of a decoded frame read in place, kept as long as its pool lives.
  struct PlaneViews {
    std::uint64_t image = 0;
    std::uint64_t pool = 0;
    std::array<VkImageView, 2> views{};
  };

  // Keep the poses: previous null, the previous pair was held.
  struct Poses {
    bool keep = false;
    const Motion* previous = nullptr;
  };
  // warp_blend to out, or to the ring slot when out is null (warp_blend_ring).
  std::expected<void, Refusal> warp(const Tensor& a, const Tensor& b, const Motion& motion,
                                    const Poses& poses, float t, const Tensor* out, const RingTarget* ring);
  // The write_ring slot: Rgba16Unorm of width × height, VkImage and semaphore of the same device, odd signal
  // after the wait; its storage view (ring_view).
  std::expected<VkImageView, Refusal> ring_slot(const RingSlotDesc& slot, const RingWrite& sync,
                                                std::uint32_t width, std::uint32_t height);
  // Submits rec, which writes the slot through view: waits for wait_value (0: nothing), signals signal_value.
  std::expected<void, Refusal> submit_ring(std::string_view stage, Recording& rec, VkImageView view,
                                           const RingSlotDesc& slot, const RingWrite& sync);
  // The previous motion of warp_blend_poses: same planes and same window as motion.
  static std::expected<void, Refusal> check_previous(const Motion& motion, const Motion* previous);
  // Recording of the key, made by body on the first pass, then submitted on the queue.
  template <class Body>
  std::expected<Recording*, Refusal> recording(const OpKey& key, Body&& body);
  // The same, with parameter words (Recorder::parameter, in the order of body) outside the key: the instant t
  // that changes at each frame (a factor of 11011/3200 at 165 Hz gives thousands) makes neither a new
  // recording nor an eviction. Among kParameterSlots recordings of the key: the one that already has these
  // words, otherwise an idle one (words rewritten), otherwise a new one, otherwise the oldest, waited for on
  // the host (the GPU is kParameterSlots runs behind).
  template <class Body>
  std::expected<Recording*, Refusal> recording_with(OpKey key, std::span<const std::uint32_t> parameters,
                                                    Body&& body);
  // The Cached of key, or nullptr.
  Cached* cached(const OpKey& key);
  // Removes the recordings whose key carries a buffer or an image destroyed since the last lookup: their
  // handle may already designate another object (destroyed_log.h).
  void forget_destroyed();
  // Destroys a view after noting it in the destruction log.
  void destroy_view(VkImageView view);
  // stage: the name of the stage in the GPU profile (gpu_profile), the same as under CUDA when there is one.
  std::expected<void, Refusal> submit(std::string_view stage, Recording& recording,
                                      std::span<const TimelinePoint> waits = {},
                                      std::span<const TimelinePoint> signals = {});
  void reclaim();
  // The image ready to read: in place if direct and if its pool allows it (sampleable, mutable format, known
  // multiplane format), from the buffer that already contains it (memo), otherwise copied (the upload thread
  // for a host image, the GPU for a Vulkan image) into a buffer other than avoid.
  std::expected<Source, Refusal> source(const DecodedFrame& frame, std::size_t avoid = SIZE_MAX,
                                        bool direct = true);
  // The buffer that already contains the image, of the requested shape and other than avoid.
  std::optional<std::size_t> memo_for(const DecodedFrame& frame, kernels::Format format, std::uint32_t width,
                                      std::uint32_t height, std::size_t avoid) const;
  // The image's planes read in place: its views, created at the first read.
  std::expected<YuvPlanes, Refusal> plane_views_for(VkImage image, kernels::Format format,
                                                    std::uint32_t width, std::uint32_t height);
  // Waits for the queue and destroys the plane views (pool change, end of life).
  void release_plane_views();
  // The image's planes can be read in place: created sampleable with mutable format, in the multiplane format
  // format, whose planes can be sampled on the device.
  bool reads_in_place(const VulkanImageAccess& access, kernels::Format format);
  std::expected<std::size_t, Refusal> staging_for(kernels::Format format, std::uint32_t width,
                                                  std::uint32_t height, MemoryUse use, std::size_t avoid);
  // Queues the host image for the upload thread (started at the first call), towards the slot buffer.
  std::expected<void, Refusal> upload(const DecodedFrame& frame, std::size_t slot,
                                      std::span<const UploadPlane> planes);
  // Waits until every queued upload is done: before the batch submission (VkContext::before_flush) and before
  // returning an upload buffer. Refusal: the upload thread gave up.
  std::expected<void, Refusal> uploads_wait();
  std::expected<void, Refusal> settle_lanes();
  std::expected<void, Refusal> copy_now(VkBuffer from, VkDeviceSize from_offset, VkBuffer to,
                                        VkDeviceSize to_offset, VkDeviceSize size);
  std::uint64_t uploads_done() const;
  void serve_uploads(const std::stop_token& stop);
  // Transition of the image to GENERAL on our queue (barrier from its state), then its copy plane by plane to
  // its buffer (copy_image) or nothing else (enter_image: read in place).
  void enter_image(VkCommandBuffer cb, const Source& src) const;
  void copy_image(VkCommandBuffer cb, const Source& src) const;
  // enter_image or copy_image depending on the source, in the recording.
  Done prepare_image(Recorder& r, const Source& src) const;
  static void add_source(OpKey& key, const Source& src);
  std::expected<void, Refusal> submit_frames(Recording& recording, std::span<Source> sources,
                                             std::span<const DecodedFrame* const> frames);
  std::expected<VkImageView, Refusal> ring_view(const RingSlotDesc& slot);

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  BackendQueue& queue_;
  KernelRunner runner_;
  std::unique_ptr<StageClock> clock_;  // nullptr: queue without timestamps
  // Work buffers of the ingestion recordings, one set per shape: each image of the decoder's pool has its
  // recording, but not its own float copy of the chroma nor of the image before reduction.
  ScratchShare ingest_scratch_;
  std::vector<Cached> recordings_;
  RetiredRecordings retired_;  // out of the cache, freed when idle (after recordings_)
  std::uint64_t uses_ = 0;
  DestroyedWatch destroyed_;
  // The inputs of rife_frames, the last one filled at the end.
  static constexpr std::size_t kMaxPlaced = 16;
  std::vector<PlacedInput> placed_;
  DestroyedWatch placed_gone_;
  PlacedInput* find_placed(const Tensor& input);
  void forget_placed(const Tensor& input);
  // The decoder's current image pool, kept alive: its handles cannot move to another pool as long as we hold
  // it. A new pool changes pool_generation_, which enters the keys of the recordings that copy from an image:
  // those of the old pool are no longer replayed.
  std::shared_ptr<const void> pool_;
  std::uintptr_t pool_id_ = 0;
  std::uint64_t pool_generation_ = 0;
  std::vector<Staging> staging_;
  std::uint64_t staging_uses_ = 0;
  std::vector<Retained> retained_;
  std::vector<PlaneViews> plane_views_;
  // Image formats whose plane sampling has been checked (reads_in_place), and verdict.
  std::vector<std::pair<std::uint32_t, bool>> plane_formats_;
  // The upload thread: the host image copies, off the GPU thread, waited for only when the batch leaves
  // (uploads_wait), usually already done. Its box receives the uploads; the count of uploads done and the
  // thread's refusal, under uploads_mutex_, wake the GPU thread. uploads_queued_ is only written by the GPU
  // thread, uploads_done_ only by the upload thread.
  Inbox<Upload> uploads_{{kUploadBound}};
  mutable std::mutex uploads_mutex_;
  std::condition_variable uploads_finished_;
  std::uint64_t uploads_queued_ = 0;
  std::uint64_t uploads_done_ = 0;
  std::optional<Refusal> upload_failure_;
  std::jthread upload_thread_;
  std::vector<RingView> ring_views_;
  std::uint32_t ring_generation_ = 0;
  // Measurements read back by the host without a copy (scores_start, flow_max_start), kPendingReadbacks slots
  // in turn; value: their point on the queue, the only thing the readback waits for. pair_reads_ has one
  // more, the last, for scores_now alone: it takes the place of no ticket.
  struct PairRead {
    std::optional<Buffer> sums;
    std::optional<Buffer> worst;
    std::uint64_t ticket = 0;
    std::uint64_t value = 0;
    std::uint32_t blocks = 0;
    std::uint32_t width = 0;  // size of the measured images, for the difference of each block
    std::uint32_t height = 0;
    double area = 0.0;      // RIFE's filled area
    float levels = 219.0F;  // luma steps of the source at measurement time
  };
  struct FlowRead {
    std::optional<Buffer> result;
    std::uint64_t ticket = 0;
    std::uint64_t value = 0;
    std::uint64_t points = 0;  // points counted in the histogram
  };
  std::array<PairRead, kPendingReadbacks + 1> pair_reads_;
  std::array<FlowRead, kPendingReadbacks> flow_reads_;
  // The pair measurement started in slot, then read back (host wait for this measurement only).
  std::expected<void, Refusal> pair_launch(PairRead& slot, const Tensor& a, const Tensor& b);
  std::expected<PairScores, Refusal> pair_read(const PairRead& slot);
  struct StatsRead {
    std::optional<Buffer> counts;
    std::uint64_t ticket = 0;
    std::uint64_t value = 0;
  };
  std::array<StatsRead, kPendingReadbacks> stats_reads_;
  std::uint64_t stats_tickets_ = 0;
  float pair_levels_ = 219.0F;  // luma steps of the last ingested source (kernels::pair_levels)
  // Its matrix: the luma of the pair measurements is the source's, as under CUDA.
  kernels::Coefficients pair_k_ = kernels::coefficients(kernels::Matrix::Bt709);
  std::uint64_t pair_tickets_ = 0;  // last tickets started, by kind
  std::uint64_t flow_tickets_ = 0;
  // The buffer of a slot, grown if needed once the run that still writes it has finished.
  std::expected<Buffer*, Refusal> readback(std::optional<Buffer>& buffer, VkDeviceSize bytes,
                                           std::uint64_t busy_until);
  // The sums of GMFSS's splats (float, the largest splat of an instant), shared by the splats one after the
  // other; splat_busy_: the ticket of the last batch that read them.
  std::optional<Buffer> splat_sums_;
  std::uint64_t splat_busy_ = 0;
  std::expected<BufferView, Refusal> splat_sums(VkDeviceSize bytes);
  std::vector<TimelinePoint> waits_;  // reused from one call to the next
  std::vector<TimelinePoint> signals_;
};

}  // namespace kirari::gpu::vk
