#include "gpu/vulkan/compute/recording.h"

#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <format>
#include <string_view>
#include <utility>

#include <spdlog/logger.h>

namespace kirari::gpu::vk {
namespace {

// Writes of the kernels and transfers, before the reads and writes of the next command.
constexpr VkPipelineStageFlags kWorkStages =
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr VkAccessFlags kWrites = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
constexpr VkAccessFlags kReadsAndWrites = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                          VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;

}  // namespace

// --- Recordings ---

Recording::~Recording() {
  // End of life: this is not a wait of the stream (host_waits does not count it). A stuck GPU keeps the pool,
  // whose command buffer may still be executing.
  if (!context_.settle(last_run())) return;
  if (pool_ != VK_NULL_HANDLE) context_.fn().vkDestroyCommandPool(context_.device(), pool_, nullptr);
}

bool Recording::idle() const {
  if (submitted_ == 0) return true;
  const auto reached = runs_.value();
  return reached && *reached >= submitted_;
}

Done Recording::set_parameters(std::span<const std::uint32_t> values) {
  if (values.size() != parameters_.size()) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("{} parameter words, {} expected", values.size(), parameters_.size()));
  }
  if (std::ranges::equal(values, parameters_)) return {};
  if (!idle()) return refuse(RefusalCode::InputMismatch, "parameters rewritten during a run");
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::memcpy(parameter_words_[i], &values[i], sizeof(std::uint32_t));
    parameters_[i] = values[i];
  }
  return {};
}

void RetiredRecordings::retire(std::unique_ptr<Recording> recording) {
  if (recording == nullptr || recording->idle()) return;  // freed here, without waiting
  collect();
  if (recordings_.size() >= kMaxRetired) recordings_.erase(recordings_.begin());
  recordings_.push_back(std::move(recording));
}

void RetiredRecordings::collect() {
  std::erase_if(recordings_, [](const std::unique_ptr<Recording>& r) { return r->idle(); });
}

// --- Opening and dependencies ---

std::expected<Recorder, Refusal> Recorder::begin(VkContext& context, MemoryAllocator& memory,
                                                 DescriptorLimits limits) {
  auto runs = TimelineSemaphore::create(context, 0);
  if (!runs) return std::unexpected(runs.error());
  auto arena = DescriptorArena::create(context, limits);
  if (!arena) return std::unexpected(arena.error());
  std::unique_ptr<Recording> recording(new Recording(context, std::move(*runs), std::move(*arena)));

  const DeviceFunctions& fn = context.fn();
  const VkCommandPoolCreateInfo pool{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                     .queueFamilyIndex = context.queue_family()};
  if (auto ok = check(fn.vkCreateCommandPool(context.device(), &pool, nullptr, &recording->pool_),
                      "vkCreateCommandPool");
      !ok) {
    return std::unexpected(ok.error());
  }
  const VkCommandBufferAllocateInfo allocate{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                             .commandPool = recording->pool_,
                                             .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                             .commandBufferCount = 1};
  if (auto ok = check(fn.vkAllocateCommandBuffers(context.device(), &allocate, &recording->command_buffer_),
                      "vkAllocateCommandBuffers");
      !ok) {
    return std::unexpected(ok.error());
  }
  // Replayable without re-recording, and submittable while the previous execution is pending: the next one
  // waits for the previous one on the runs semaphore.
  const VkCommandBufferBeginInfo info{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                      .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT};
  if (auto ok = check(fn.vkBeginCommandBuffer(recording->command_buffer_, &info), "vkBeginCommandBuffer");
      !ok) {
    return std::unexpected(ok.error());
  }
  return Recorder(context, memory, std::move(recording));
}

Done Recorder::open() const {
  if (recording_ == nullptr) return refuse(RefusalCode::InputMismatch, "recording already finished");
  return {};
}

static bool written(std::uint64_t writes, std::size_t i) {
  return i >= 64 || ((writes >> i) & 1U) != 0;
}

bool Recorder::depends(std::span<const BufferView> buffers, bool images, std::uint64_t writes) const {
  if (touched_all_ || (images && touched_images_)) return true;
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    const BufferView& view = buffers[i];
    const bool write = written(writes, i);
    for (const Touched& t : touched_) {
      if ((write || t.write) && t.buffer == view.buffer && t.offset < view.offset + view.size &&
          view.offset < t.offset + t.size)
        return true;
    }
  }
  return false;
}

namespace {

void note(std::vector<std::uintptr_t>& list, std::uintptr_t key) {
  if (std::ranges::find(list, key) == list.end()) list.push_back(key);
}

std::uintptr_t key_of(VkBuffer buffer) {
  return reinterpret_cast<std::uintptr_t>(buffer);  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
}

}  // namespace

void Recorder::touch(std::span<const BufferView> buffers, std::uintptr_t images, std::uint64_t writes) {
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    const BufferView& view = buffers[i];
    const bool write = written(writes, i);
    touched_.push_back({.buffer = view.buffer, .offset = view.offset, .size = view.size, .write = write});
    note(write ? recording_->writes_ : recording_->reads_, key_of(view.buffer));
  }
  if (images == 0) return;
  touched_images_ = true;
  note(recording_->writes_, images);
}

bool lab_loose = false;
void Recorder::barrier() {
  if (touched_.empty() && !touched_images_ && !touched_all_) return;
  const VkMemoryBarrier memory{
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = kWrites, .dstAccessMask = kReadsAndWrites};
  static const bool loose = std::getenv("KIRARI_AB_NO_BARRIER") != nullptr;
  if (!(loose && lab_loose))
    context_->fn().vkCmdPipelineBarrier(recording_->command_buffer_, kWorkStages, kWorkStages, 0, 1, &memory, 0,
                                        nullptr, 0, nullptr);
  ++recording_->barriers_;
  alone_ = true;
  touched_.clear();
  touched_images_ = false;
  touched_all_ = false;
}

Done Recorder::check_view(const BufferView& view, std::string_view what) const {
  const DeviceCaps& caps = context_->caps();
  if (view.buffer == VK_NULL_HANDLE || view.size == 0) {
    return refuse(RefusalCode::InputMismatch, std::format("{}: empty buffer view", what));
  }
  if (caps.min_storage_buffer_alignment > 1 && view.offset % caps.min_storage_buffer_alignment != 0) {
    return refuse(RefusalCode::InputMismatch, std::format("{}: offset {} not a multiple of {}", what,
                                                          view.offset, caps.min_storage_buffer_alignment));
  }
  if (view.size > caps.max_storage_buffer_range) {
    return refuse(RefusalCode::InputMismatch, std::format("{}: view of {} B, the device binds {} at most",
                                                          what, view.size, caps.max_storage_buffer_range));
  }
  return {};
}

// --- Work buffers and constants ---

std::expected<std::shared_ptr<const Buffer>, Refusal> ScratchShare::take(const VkContext& context,
                                                                         MemoryAllocator& memory,
                                                                         VkDeviceSize bytes,
                                                                         std::size_t rank) {
  std::erase_if(entries_, [](const Entry& e) { return e.buffer.expired(); });
  for (const Entry& e : entries_) {
    if (e.bytes != bytes || e.rank != rank) continue;
    if (std::shared_ptr<const Buffer> alive = e.buffer.lock()) return alive;
  }
  auto buffer = Buffer::create(context, memory, bytes, MemoryUse::Device);
  if (!buffer) return std::unexpected(buffer.error());
  auto made = std::make_shared<const Buffer>(std::move(*buffer));
  entries_.push_back({.bytes = bytes, .rank = rank, .buffer = made});
  return made;
}

std::size_t ScratchShare::buffers() const {
  return static_cast<std::size_t>(
      std::ranges::count_if(entries_, [](const Entry& e) { return !e.buffer.expired(); }));
}

std::expected<BufferView, Refusal> Recorder::scratch(VkDeviceSize bytes, MemoryUse use) {
  if (auto ok = open(); !ok) return std::unexpected(ok.error());
  if (share_ != nullptr && use == MemoryUse::Device) {
    auto shared = share_->take(*context_, *memory_, bytes, shared_rank_++);
    if (!shared) return std::unexpected(shared.error());
    const BufferView view = (*shared)->view();
    recording_->shared_.push_back(std::move(*shared));
    return view;
  }
  auto buffer = Buffer::create(*context_, *memory_, bytes, use);
  if (!buffer) return std::unexpected(buffer.error());
  const BufferView view = buffer->view();
  recording_->owned_.push_back(std::move(*buffer));
  return view;
}

std::expected<BufferView, Refusal> Recorder::constants(std::span<const std::byte> bytes) {
  auto view = scratch(bytes.size(), MemoryUse::Upload);
  if (!view) return view;
  std::memcpy(recording_->owned_.back().mapped(), bytes.data(), bytes.size());
  return view;
}

std::expected<BufferView, Refusal> Recorder::parameter(std::uint32_t value) {
  auto view = scratch(sizeof value, MemoryUse::Upload);
  if (!view) return view;
  std::byte* word = recording_->owned_.back().mapped();
  std::memcpy(word, &value, sizeof value);
  recording_->parameters_.push_back(value);
  recording_->parameter_words_.push_back(word);
  return view;
}

// --- Commands ---

Done Recorder::check_groups(const Pipeline& pipeline, const std::array<std::uint32_t, 3>& groups) const {
  const DeviceCaps& caps = context_->caps();
  for (std::size_t axis = 0; axis < groups.size(); ++axis) {
    if (groups[axis] == 0 || groups[axis] > caps.max_workgroup_count[axis]) {
      return refuse(RefusalCode::FeatureUnavailable,
                    std::format("{}: {} groups on axis {}, from 1 to {} allowed", pipeline.name(),
                                groups[axis], axis, caps.max_workgroup_count[axis]));
    }
  }
  return {};
}

Done Recorder::launch(const Pipeline& pipeline, std::span<const BufferView> buffers,
                      std::span<const VkImageView> images, std::span<const std::byte> push,
                      const std::array<std::uint32_t, 3>& groups) {
  auto set = recording_->arena_.bind(pipeline, buffers, images);
  if (!set) return std::unexpected(set.error());
  const DeviceFunctions& fn = context_->fn();
  const VkCommandBuffer cb = recording_->command_buffer_;
  fn.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle());
  fn.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout(), 0, 1, &*set, 0, nullptr);
  if (!push.empty()) {
    fn.vkCmdPushConstants(cb, pipeline.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          static_cast<std::uint32_t>(push.size()), push.data());
  }
  fn.vkCmdDispatch(cb, groups[0], groups[1], groups[2]);
  ++recording_->dispatches_;
  return {};
}

Done Recorder::dispatch(const Pipeline& pipeline, std::span<const BufferView> buffers,
                        std::span<const VkImageView> images, std::span<const std::byte> push,
                        std::array<std::uint32_t, 3> groups, DispatchOrder order, std::uintptr_t images_key) {
  if (auto ok = open(); !ok) return ok;
  if (buffers.size() != pipeline.buffers() || images.size() != pipeline.images() + pipeline.sampled() ||
      push.size() != pipeline.push_bytes()) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("{}: {} buffers, {} images and {} B of push, {}, {} and {} expected",
                              pipeline.name(), buffers.size(), images.size(), push.size(), pipeline.buffers(),
                              pipeline.images() + pipeline.sampled(), pipeline.push_bytes()));
  }
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    if (auto ok = check_view(buffers[i], std::format("{} binding {}", pipeline.name(), i)); !ok) return ok;
  }
  if (auto ok = check_groups(pipeline, groups); !ok) return ok;
  std::uint64_t writes = ~std::uint64_t{0};
  for (std::uint32_t i = 0; i < buffers.size() && i < 64; ++i) {
    if (pipeline.reads_only(i)) writes &= ~(std::uint64_t{1} << i);
  }
  if (order == DispatchOrder::AfterPrevious && depends(buffers, !images.empty(), writes)) barrier();
  if (auto ok = launch(pipeline, buffers, images, push, groups); !ok) return ok;
  touch(buffers, images.empty() ? 0 : images_key, writes);
  return accompany();
}

Done Recorder::dispatch_reaching(const Pipeline& pipeline, const Reached& reached,
                                 std::span<const std::byte> push, std::array<std::uint32_t, 3> groups) {
  if (auto ok = open(); !ok) return ok;
  if (!context_->caps().enabled.buffer_device_address)
    return refuse(RefusalCode::FeatureUnavailable, std::format("{}: no buffer addresses", pipeline.name()));
  if (pipeline.buffers() != 0 || pipeline.images() + pipeline.sampled() != 0 ||
      push.size() != pipeline.push_bytes()) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("{}: {} buffers, {} images and {} B of push, none, none and {} expected",
                              pipeline.name(), pipeline.buffers(), pipeline.images() + pipeline.sampled(),
                              push.size(), pipeline.push_bytes()));
  }
  std::vector<BufferView> views(reached.reads.begin(), reached.reads.end());
  views.insert(views.end(), reached.writes.begin(), reached.writes.end());
  if (views.size() > 64)
    return refuse(RefusalCode::InputMismatch, std::format("{}: {} views", pipeline.name(), views.size()));
  for (const BufferView& view : views) {
    if (view.buffer == VK_NULL_HANDLE || view.size == 0)
      return refuse(RefusalCode::InputMismatch, std::format("{}: empty buffer view", pipeline.name()));
  }
  if (auto ok = check_groups(pipeline, groups); !ok) return ok;
  std::uint64_t writes = 0;
  for (std::size_t i = reached.reads.size(); i < views.size(); ++i) writes |= std::uint64_t{1} << i;
  if (depends(views, false, writes)) barrier();
  if (auto ok = launch(pipeline, {}, {}, push, groups); !ok) return ok;
  touch(views, 0, writes);
  return accompany();
}

void Recorder::beside(std::vector<Piece> pieces) {
  std::ranges::reverse(pieces);
  pieces_ = std::move(pieces);
}

Done Recorder::accompany() {
  if (!alone_ || pieces_.empty()) return {};
  alone_ = false;
  const Piece piece = std::move(pieces_.back());
  pieces_.pop_back();
  // What the piece records has no company of its own.
  std::vector<Piece> others = std::exchange(pieces_, {});
  Done done = piece(*this);
  pieces_ = std::move(others);
  return done;
}

Done Recorder::settle() {
  while (!pieces_.empty()) {
    alone_ = true;
    if (auto ok = accompany(); !ok) return ok;
  }
  return {};
}

Done Recorder::fill(const BufferView& view, std::uint32_t value) {
  if (auto ok = open(); !ok) return ok;
  if (view.buffer == VK_NULL_HANDLE || view.size == 0 || view.offset % 4 != 0 || view.size % 4 != 0) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("fill of {} B at offset {}: multiples of 4 expected", view.size, view.offset));
  }
  const std::span<const BufferView> views(&view, 1);
  if (depends(views, false)) barrier();
  context_->fn().vkCmdFillBuffer(recording_->command_buffer_, view.buffer, view.offset, view.size, value);
  touch(views, 0);
  return {};
}

Done Recorder::copy(const BufferView& from, const BufferView& to) {
  if (auto ok = open(); !ok) return ok;
  if (from.buffer == VK_NULL_HANDLE || to.buffer == VK_NULL_HANDLE || from.size == 0 || from.size != to.size)
    return refuse(RefusalCode::InputMismatch, std::format("copy of {} B over {} B", from.size, to.size));
  const std::array views{from, to};
  constexpr std::uint64_t kWritten = 0b10;
  if (depends(views, false, kWritten)) barrier();
  const VkBufferCopy region{.srcOffset = from.offset, .dstOffset = to.offset, .size = from.size};
  context_->fn().vkCmdCopyBuffer(recording_->command_buffer_, from.buffer, to.buffer, 1, &region);
  touch(views, 0, kWritten);
  return {};
}

Done Recorder::commands(const std::function<void(VkCommandBuffer)>& record) {
  if (auto ok = open(); !ok) return ok;
  barrier();
  record(recording_->command_buffer_);
  touched_all_ = true;
  recording_->unknown_access_ = true;
  return {};
}

Done Recorder::commands(const std::function<void(VkCommandBuffer)>& record,
                        std::span<const BufferView> writes, bool images) {
  if (auto ok = open(); !ok) return ok;
  barrier();
  record(recording_->command_buffer_);
  touched_all_ = true;
  for (const BufferView& view : writes) note(recording_->writes_, key_of(view.buffer));
  if (images) note(recording_->writes_, Recording::kImageAccess);
  return {};
}

std::expected<std::unique_ptr<Recording>, Refusal> Recorder::finish() {
  if (auto ok = open(); !ok) return std::unexpected(ok.error());
  // Everything the recording writes becomes visible to the host (after waiting for its execution) and to the
  // transfers that follow on the queue.
  const VkMemoryBarrier memory{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                               .srcAccessMask = kWrites,
                               .dstAccessMask = kReadsAndWrites | VK_ACCESS_HOST_READ_BIT};
  const DeviceFunctions& fn = context_->fn();
  fn.vkCmdPipelineBarrier(recording_->command_buffer_, kWorkStages, kWorkStages | VK_PIPELINE_STAGE_HOST_BIT,
                          0, 1, &memory, 0, nullptr, 0, nullptr);
  if (auto ok = check(fn.vkEndCommandBuffer(recording_->command_buffer_), "vkEndCommandBuffer"); !ok) {
    return std::unexpected(ok.error());
  }
  recording_->finished_ = true;
  return std::move(recording_);
}

}  // namespace kirari::gpu::vk
