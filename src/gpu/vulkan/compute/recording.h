// Recording of a reusable command buffer: written once by a Recorder (dispatches, fills, barriers between
// them), then replayed at each submission (VkContext::submit). Each execution signals the next value of the
// recording's timeline semaphore, and the next one waits for it on the GPU: two executions never overlap,
// without a host wait. The recording owns its work and constant buffers (or shares them, ScratchShare); the
// buffers and images bound by the caller must live as long as it does.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/descriptors.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/refuse.h"
#include "gpu/vulkan/compute/sync.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

class Recording {
 public:
  Recording(const Recording&) = delete;
  Recording& operator=(const Recording&) = delete;
  Recording(Recording&&) = delete;
  Recording& operator=(Recording&&) = delete;
  // Waits for the end of the last submitted execution before freeing anything.
  ~Recording();

  const VkContext& context() const { return context_; }
  bool finished() const { return finished_; }
  std::uint32_t dispatches() const { return dispatches_; }
  std::uint32_t barriers() const { return barriers_; }    // between dependent commands (except the final one)
  std::uint64_t submitted() const { return submitted_; }  // submitted executions
  // Reached when the last submitted execution completes; value 0 before the first.
  TimelinePoint last_run() const { return runs_.at(submitted_); }
  const TimelineSemaphore& runs() const { return runs_; }
  // What the recording reads and writes, for the ordering between lanes (gpu/lanes.h): the bound VkBuffers (a
  // readonly binding only counts as read), kImageAccess for any image, except those of a set that its caller
  // names (ImageSet::key). An unknown access (Recorder::commands without a list): unknown_access, everything
  // must be waited for.
  static constexpr std::uintptr_t kImageAccess = 1;
  std::span<const std::uintptr_t> reads() const { return reads_; }
  std::span<const std::uintptr_t> writes() const { return writes_; }
  bool unknown_access() const { return unknown_access_; }
  // The last submitted execution is finished, or none was submitted: a check, without waiting. An execution
  // still in the context's batch (VkContext::enqueue) is not finished.
  bool idle() const;

  // The parameter words (the instant of a warp, of a splat), in the order of Recorder::parameter: the kernels
  // read them at each execution, and they change between two without re-recording.
  std::span<const std::uint32_t> parameters() const { return parameters_; }
  // Rewrites the words; only when stopped (idle), otherwise the GPU would read them while they change.
  // Refusal InputMismatch: another number of words, or an execution in progress.
  Done set_parameters(std::span<const std::uint32_t> values);

 private:
  friend class Recorder;
  friend class VkContext;
  Recording(VkContext& context, TimelineSemaphore runs, DescriptorArena arena)
      : context_(context), runs_(std::move(runs)), arena_(std::move(arena)) {}

  VkContext& context_;
  TimelineSemaphore runs_;
  DescriptorArena arena_;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkCommandBuffer command_buffer_ = VK_NULL_HANDLE;
  std::vector<Buffer> owned_;
  std::vector<std::shared_ptr<const Buffer>> shared_;  // work buffers of a ScratchShare
  std::vector<std::shared_ptr<const void>> held_;      // Recorder::hold
  std::vector<std::uint32_t> parameters_;
  std::vector<std::byte*> parameter_words_;  // the mapping of each word, in owned_
  std::uint32_t dispatches_ = 0;
  std::uint32_t barriers_ = 0;
  std::uint64_t submitted_ = 0;
  bool finished_ = false;
  std::vector<std::uintptr_t> reads_;
  std::vector<std::uintptr_t> writes_;
  bool unknown_access_ = false;
};

// Recordings out of a cache (eviction, destroyed buffer) while the GPU may still be running the last one:
// kept until they stop (Recording::idle) instead of a host wait at eviction, then freed by collect(). Beyond
// kMaxRetired, the oldest is freed at once (~Recording waits for its end). The buffers they bind must outlive
// them, as with the cache.
class RetiredRecordings {
 public:
  static constexpr std::size_t kMaxRetired = 32;

  RetiredRecordings() = default;
  RetiredRecordings(const RetiredRecordings&) = delete;
  RetiredRecordings& operator=(const RetiredRecordings&) = delete;
  RetiredRecordings(RetiredRecordings&&) = default;
  RetiredRecordings& operator=(RetiredRecordings&&) = default;
  ~RetiredRecordings() = default;

  void retire(std::unique_ptr<Recording> recording);
  // Frees those that have stopped: a check on their semaphore, without waiting.
  void collect();
  std::size_t size() const { return recordings_.size(); }

 private:
  std::vector<std::unique_ptr<Recording>> recordings_;
};

// Work buffers that recordings of the same operation share (Recorder::share_scratch), one per size and per
// rank in the recording, instead of one set per recording: the ingestion of a decoded frame read in place is
// recorded once per frame of the decoder's batch, and each kept its own (in downscaled 4K, about 170 MB).
// Safe for work that does not outlive the execution (nothing is read back from one execution to the next or
// by the host): on the same queue, the final barrier of a recording precedes everything that follows; between
// two lanes, the order follows what each writes (Recording::writes), the shared buffer included. A buffer
// lives as long as a recording binds it.
class ScratchShare {
 public:
  // The Device buffer of bytes bytes of rank rank, that of another recording if it is still alive. Refusal:
  // those of Buffer::create.
  std::expected<std::shared_ptr<const Buffer>, Refusal> take(const VkContext& context,
                                                             MemoryAllocator& memory, VkDeviceSize bytes,
                                                             std::size_t rank);
  // Buffers still bound by a recording.
  std::size_t buffers() const;

 private:
  struct Entry {
    VkDeviceSize bytes = 0;
    std::size_t rank = 0;
    std::weak_ptr<const Buffer> buffer;
  };
  std::vector<Entry> entries_;
};

// What a dispatch waits for: what precedes it and touches one of its buffers or an image (a barrier before
// it, only then), or nothing (no barrier, even on a common buffer: it writes nothing the previous one reads
// and does not read what it writes, like the atomic additions of splats onto distinct sums).
enum class DispatchOrder : std::uint8_t { AfterPrevious, BesidePrevious };

// What a shader reaches by address.
struct Reached {
  std::span<const BufferView> reads;
  std::span<const BufferView> writes;
};

extern bool lab_loose;  // LAB
class Recorder {
 public:
  // Refusal: those of DescriptorArena::create, VulkanCallFailed.
  static std::expected<Recorder, Refusal> begin(VkContext& context, MemoryAllocator& memory,
                                                DescriptorLimits limits = {});

  VkContext& context() const { return *context_; }
  MemoryAllocator& memory() const { return *memory_; }

  // Work buffer owned by the recording, or taken from the given ScratchShare (share_scratch) for a Device
  // buffer.
  std::expected<BufferView, Refusal> scratch(VkDeviceSize bytes, MemoryUse use = MemoryUse::Device);
  // The following Device work buffers come from share, which must outlive the recording; null: owned by the
  // recording alone.
  void share_scratch(ScratchShare* share) { share_ = share; }
  // Host data frozen into the recording (weight tables): an Upload buffer filled now, read at each execution.
  std::expected<BufferView, Refusal> constants(std::span<const std::byte> bytes);
  // A parameter word, value first: a 4-byte Upload buffer that the kernels read at each execution and that
  // Recording::set_parameters rewrites between two. What only changes it (the instant t) thus does not need a
  // new recording.
  std::expected<BufferView, Refusal> parameter(std::uint32_t value);

  // What the recording binds and its caller may let go before it: kept as long as the recording is.
  void hold(std::shared_ptr<const void> bound) {
    if (bound != nullptr) recording_->held_.push_back(std::move(bound));
  }

  // A dispatch, after a barrier on everything before it in the recording if a command since the last barrier
  // has touched one of its buffers (a range that overlaps one of its own, one of the two written: a readonly
  // binding of the shader only counts as read) or an image (order AfterPrevious); without a barrier, beside
  // the previous one (BesidePrevious). images: the pipeline's storage views, then its sampled views, known to
  // the other lanes as images_key. Refusal: InputMismatch (number of buffers, images or push bytes different
  // from the pipeline; empty, misaligned or too large view), FeatureUnavailable (groups beyond the limits),
  // GpuMemoryExhausted (descriptor pools full, DescriptorArena::kMaxPools).
  Done dispatch(const Pipeline& pipeline, std::span<const BufferView> buffers,
                std::span<const VkImageView> images, std::span<const std::byte> push,
                std::array<std::uint32_t, 3> groups, DispatchOrder order = DispatchOrder::AfterPrevious,
                std::uintptr_t images_key = Recording::kImageAccess);

  // The same for a shader that no binding ties to its buffers: it reaches them by the addresses of its push
  // block (address_of), and the caller says which ones it reads and writes. Refusal: those of dispatch.
  Done dispatch_reaching(const Pipeline& pipeline, const Reached& reached, std::span<const std::byte> push,
                         std::array<std::uint32_t, 3> groups);

  // Work that nothing recorded next waits for, before settle(): one piece goes beside the first command after
  // each barrier, to occupy what small dispatches leave of the card until the next barrier. A piece waits for
  // what it reads, like any command: those that follow each other find the barrier between them.
  using Piece = std::function<Done(Recorder&)>;
  void beside(std::vector<Piece> pieces);
  // Records the pieces that remain.
  Done settle();

  // Fills the view with value at each execution (offset and size multiples of 4), after a barrier if a
  // command since the last one has touched the range.
  Done fill(const BufferView& view, std::uint32_t value);

  // Copies `from` over `to`, a view of the same size that it does not meet, at each execution, after a
  // barrier if a command since the last one has written the one or touched the other.
  Done copy(const BufferView& from, const BufferView& to);

  // Commands written by the caller with its own functions (copies, timestamps), after a barrier on everything
  // before; what follows waits for them too (their accesses are unknown: the next command has its barrier).
  // Refusal InputMismatch: already ended.
  Done commands(const std::function<void(VkCommandBuffer)>& record);
  // The same, when the caller knows what its commands write (writes, and the images if images): the ordering
  // between lanes then only waits for what touches them.
  Done commands(const std::function<void(VkCommandBuffer)>& record, std::span<const BufferView> writes,
                bool images);

  // Final barrier towards the host and the transfers, then vkEndCommandBuffer. The Recorder is then empty.
  // Refusal InputMismatch: already ended.
  std::expected<std::unique_ptr<Recording>, Refusal> finish();

 private:
  Recorder(VkContext& context, MemoryAllocator& memory, std::unique_ptr<Recording> recording)
      : context_(&context), memory_(&memory), recording_(std::move(recording)) {}
  struct Touched {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    bool write = true;
  };
  Done open() const;
  // The groups of a dispatch are within the device's limits.
  Done check_groups(const Pipeline& pipeline, const std::array<std::uint32_t, 3>& groups) const;
  // Binds the pipeline and its set, writes the push block and launches the groups.
  Done launch(const Pipeline& pipeline, std::span<const BufferView> buffers,
              std::span<const VkImageView> images, std::span<const std::byte> push,
              const std::array<std::uint32_t, 3>& groups);
  // A command since the last barrier has written one of these views, or touched it if it is written (writes:
  // bit i for view i; all written by default), or an image if images.
  bool depends(std::span<const BufferView> buffers, bool images,
               std::uint64_t writes = ~std::uint64_t{0}) const;
  // images: the key of the images that the command touches, 0 for none.
  void touch(std::span<const BufferView> buffers, std::uintptr_t images,
             std::uint64_t writes = ~std::uint64_t{0});
  // Memory barrier on everything before, if something touched remains.
  void barrier();
  // The next piece of beside(), if a barrier has just been placed.
  Done accompany();
  Done check_view(const BufferView& view, std::string_view what) const;

  VkContext* context_;
  MemoryAllocator* memory_;
  std::unique_ptr<Recording> recording_;
  // What the commands have touched since the last barrier: the next one only places one if it depends on it.
  std::vector<Touched> touched_;
  bool touched_images_ = false;
  bool touched_all_ = false;   // commands(): unknown accesses
  std::vector<Piece> pieces_;  // of beside(), the next one last
  bool alone_ = false;         // no piece since the last barrier
  ScratchShare* share_ = nullptr;
  std::size_t shared_rank_ = 0;  // rank of the next shared buffer
};

}  // namespace kirari::gpu::vk
