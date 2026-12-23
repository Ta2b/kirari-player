// Submission on the compute queue (in batches), host waits and disposable command buffers.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <format>
#include <functional>
#include <optional>
#include <span>
#include <thread>
#include <vector>

#include <spdlog/logger.h>

#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {
namespace {

// Beyond this, the batch goes out without waiting for the next flush: bounds the latency and the memory.
constexpr std::size_t kMaxBatch = 64;

// Gives the disposable command buffer back to its pool when the submission is finished or did not happen.
class OnceBuffer {
 public:
  OnceBuffer(const DeviceFunctions& fn, VkDevice device, VkCommandPool pool)
      : fn_(fn), device_(device), pool_(pool) {}
  OnceBuffer(const OnceBuffer&) = delete;
  OnceBuffer& operator=(const OnceBuffer&) = delete;
  OnceBuffer(OnceBuffer&&) = delete;
  OnceBuffer& operator=(OnceBuffer&&) = delete;
  ~OnceBuffer() {
    if (buffer != VK_NULL_HANDLE && !pending) fn_.vkFreeCommandBuffers(device_, pool_, 1, &buffer);
  }

  VkCommandBuffer buffer = VK_NULL_HANDLE;
  bool pending = false;  // submitted and not yet waited for: freeing it would be invalid

 private:
  const DeviceFunctions& fn_;
  VkDevice device_;
  VkCommandPool pool_;
};

}  // namespace

// --- Submission ---

Done VkContext::queue_submit(std::span<const VkSubmitInfo> infos, std::size_t lane) {
  // The queues of the extra lanes are ours alone: only the main one goes through the lock.
  const bool main = lane == 0;
  if (lost()) return refuse(RefusalCode::DeviceLost, "vkQueueSubmit: device lost earlier, restart");
  VkResult result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
  if (failing_submits_ > 0) {
    --failing_submits_;  // tests: fail_next_submits
  } else {
    if (main && lock_queue_) lock_queue_();
    result = device_fn_.vkQueueSubmit(main ? queue_ : lane_queues_[lane - 1],
                                      static_cast<std::uint32_t>(infos.size()), infos.data(), VK_NULL_HANDLE);
    if (main && unlock_queue_) unlock_queue_();
  }
  ++queue_submits_;
  submit_infos_ += infos.size();
  if (result == VK_SUCCESS && !infos.empty() && infos.back().signalSemaphoreCount > 0) {
    const VkSubmitInfo& info = infos.back();
    const auto* timeline = static_cast<const VkTimelineSemaphoreSubmitInfo*>(info.pNext);
    last_submitted_[lane] = {.semaphore = info.pSignalSemaphores[0],
                             .value = timeline->pSignalSemaphoreValues[0]};
  }
  return observe(result, "vkQueueSubmit");
}

// --- Waiting for timeline points ---

bool VkContext::settle(std::optional<TimelinePoint> point) {
  // Without a point: the last submission of each lane.
  return point ? settle(std::span(&*point, 1)) : settle(std::span<const TimelinePoint>(last_submitted_));
}

std::chrono::nanoseconds VkContext::settle_timeout() const {
  const auto longest = std::chrono::nanoseconds(longest_wait_ns_.load(std::memory_order_relaxed));
  return std::clamp<std::chrono::nanoseconds>(
      longest * kSettleFactor, settle_floor_,
      std::max<std::chrono::nanoseconds>(settle_floor_, kSettleCeiling));
}

void VkContext::note_wait(std::chrono::steady_clock::time_point since) {
  const std::int64_t took = (std::chrono::steady_clock::now() - since).count();
  std::int64_t seen = longest_wait_ns_.load(std::memory_order_relaxed);
  while (took > seen && !longest_wait_ns_.compare_exchange_weak(seen, took, std::memory_order_relaxed)) {
  }
}

bool VkContext::reaches_all_lanes(std::span<const TimelinePoint> points) const {
  return std::ranges::all_of(last_submitted_, [&](const TimelinePoint& last) {
    return last.semaphore == VK_NULL_HANDLE || last.value == 0 ||
           std::ranges::any_of(points, [&](const TimelinePoint& p) {
             return p.semaphore == last.semaphore && p.value >= last.value;
           });
  });
}

void VkContext::drain_retired() const {
  std::vector<std::function<void()>> retired;
  {
    const std::scoped_lock lock(retired_mutex_);
    retired.swap(retired_);
  }
  for (auto it = retired.rbegin(); it != retired.rend(); ++it) (*it)();
}

VkResult VkContext::wait_points(std::span<const TimelinePoint> points,
                                std::chrono::nanoseconds timeout) const {
  std::vector<VkSemaphore> semaphores;
  std::vector<std::uint64_t> values;
  for (const TimelinePoint& target : points) {
    if (target.semaphore == VK_NULL_HANDLE || target.value == 0) continue;
    semaphores.push_back(target.semaphore);
    values.push_back(target.value);
  }
  if (semaphores.empty()) return VK_SUCCESS;
  const VkSemaphoreWaitInfo wait{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                                 .semaphoreCount = static_cast<std::uint32_t>(semaphores.size()),
                                 .pSemaphores = semaphores.data(),
                                 .pValues = values.data()};
  return device_fn_.vkWaitSemaphores(device_, &wait, static_cast<std::uint64_t>(timeout.count()));
}

void VkContext::take_as_stuck() {
  stalled_on_ = last_submitted_;
  stalled_.store(true, std::memory_order_release);
}

bool VkContext::settle(std::span<const TimelinePoint> points) {
  // The batch goes out first, even under a stuck GPU: it does not keep a destroyed recording, and work still
  // pending would read the resource after its end of life.
  if (auto flushed = flush(); !flushed) log().error("end of life: {}", flushed.error().detail);
  const std::uint64_t value = points.empty() ? 0 : std::ranges::max(points, {}, &TimelinePoint::value).value;
  if (value == 0) return true;  // nothing was ever submitted
  const bool was_stalled = stalled();
  // A GPU already taken as stuck is no longer waited for: a simple check. A lost device is not rearmed.
  const std::chrono::nanoseconds timeout = was_stalled ? std::chrono::nanoseconds::zero() : settle_timeout();
  if (was_stalled && lost()) return false;
  const auto since = std::chrono::steady_clock::now();
  const VkResult result = wait_points(points, timeout);
  if (result == VK_SUCCESS) {
    if (!was_stalled) {
      note_wait(since);
    } else if (wait_points(stalled_on_, std::chrono::nanoseconds::zero()) == VK_SUCCESS) {
      stalled_.store(false, std::memory_order_release);
      log().info("end of life: the GPU caught up with value {}, the waits resume", value);
      // Everything submitted is done: what the stall had kept can go, also on an adopted device, whose
      // context never waits for the whole device.
      if (reaches_all_lanes(points)) drain_retired();
    }
    return true;
  }
  if (result == VK_ERROR_DEVICE_LOST) mark_lost();
  take_as_stuck();
  if (was_stalled) return false;
  log().error("end of life: the GPU did not reach value {} in {} ms ({}); its resources stay in place", value,
              std::chrono::duration_cast<std::chrono::milliseconds>(timeout).count(),
              result == VK_TIMEOUT ? "timeout" : "device lost");
  return false;
}

void VkContext::drain() {
  if (auto flushed = flush(); !flushed) log().error("end of the work: {}", flushed.error().detail);
  const auto since = std::chrono::steady_clock::now();
  bool told = false;
  VkResult result = VK_TIMEOUT;
  while ((result = wait_points(last_submitted_, kSettleFloor)) == VK_TIMEOUT) {
    if (!told)
      log().warn("end of the work: the GPU is still busy after {} ms, waiting", kSettleFloor.count());
    told = true;
  }
  if (result != VK_SUCCESS) {
    if (auto seen = observe(result, "vkWaitSemaphores"); !seen)
      log().error("end of the work: {}", seen.error().detail);
    return;
  }
  note_wait(since);
  if (stalled()) settle();
}

// --- Queuing and grouping ---

Done VkContext::submit(Recording& recording, std::span<const TimelinePoint> waits,
                       std::span<const TimelinePoint> signals) {
  if (auto ok = enqueue(recording, waits, signals); !ok) return ok;
  return flush();
}

Done VkContext::enqueue(Recording& recording, std::span<const TimelinePoint> waits,
                        std::span<const TimelinePoint> signals) {
  return enqueue(recording, waits, signals, 0);
}

Done VkContext::enqueue_join(std::span<const TimelinePoint> waits, std::span<const TimelinePoint> signals,
                             std::size_t lane) {
  if (lane >= queue_lanes()) return refuse(RefusalCode::InputMismatch, "lane without a queue");
  for (const TimelinePoint& point : waits) {
    if (point.semaphore == VK_NULL_HANDLE)
      return refuse(RefusalCode::InputMismatch, "wait on a null semaphore");
  }
  if (signals.empty() || signals.front().semaphore == VK_NULL_HANDLE)
    return refuse(RefusalCode::InputMismatch, "join without a signal");
  if (batched_ == kMaxBatch) {
    if (auto ok = flush(); !ok) return ok;
  }
  if (batched_ == batch_.size()) batch_.emplace_back();
  Batched& entry = batch_[batched_];
  entry.recording = nullptr;
  entry.lane = lane;
  entry.own_waits = 0;
  entry.wait_semaphores.clear();
  entry.wait_values.clear();
  for (const TimelinePoint& point : waits) {
    entry.wait_semaphores.push_back(point.semaphore);
    entry.wait_values.push_back(point.value);
  }
  entry.signal_semaphores.clear();
  entry.signal_values.clear();
  for (const TimelinePoint& point : signals) {
    entry.signal_semaphores.push_back(point.semaphore);
    entry.signal_values.push_back(point.value);
  }
  ++batched_;
  return {};
}

Done VkContext::enqueue(Recording& recording, std::span<const TimelinePoint> waits,
                        std::span<const TimelinePoint> signals, std::size_t lane) {
  if (lane >= queue_lanes()) return refuse(RefusalCode::InputMismatch, "lane without a queue");
  if (&recording.context_ != this) {
    return refuse(RefusalCode::InputMismatch, "recording from another Vulkan context");
  }
  if (!recording.finished_) return refuse(RefusalCode::InputMismatch, "recording not finished");
  for (const TimelinePoint& point : waits) {
    if (point.semaphore == VK_NULL_HANDLE)
      return refuse(RefusalCode::InputMismatch, "wait on a null semaphore");
  }
  for (const TimelinePoint& point : signals) {
    if (point.semaphore == VK_NULL_HANDLE)
      return refuse(RefusalCode::InputMismatch, "signal of a null semaphore");
  }
  if (batched_ == kMaxBatch) {
    if (auto ok = flush(); !ok) return ok;
  }
  if (batched_ == batch_.size()) batch_.emplace_back();
  Batched& entry = batch_[batched_];
  entry.recording = &recording;
  entry.lane = lane;
  entry.wait_semaphores.clear();
  entry.wait_values.clear();
  // The previous execution of the same recording, waited for on the GPU (within the same batch if needed: a
  // timeline semaphore can wait for a value signalled earlier in the call).
  entry.own_waits = 0;
  if (recording.submitted_ > 0) {
    entry.wait_semaphores.push_back(recording.runs_.handle());
    entry.wait_values.push_back(recording.submitted_);
    entry.own_waits = 1;
  }
  for (const TimelinePoint& point : waits) {
    entry.wait_semaphores.push_back(point.semaphore);
    entry.wait_values.push_back(point.value);
  }
  entry.signal_semaphores.assign(1, recording.runs_.handle());
  entry.signal_values.assign(1, recording.submitted_ + 1);
  for (const TimelinePoint& point : signals) {
    entry.signal_semaphores.push_back(point.semaphore);
    entry.signal_values.push_back(point.value);
  }
  ++batched_;
  ++recording.submitted_;
  return {};
}

namespace {

// The value signalled for this semaphore by the group, if it signals it.
std::optional<std::uint64_t> signalled(std::span<const VkSemaphore> semaphores,
                                       std::span<const std::uint64_t> values, VkSemaphore semaphore) {
  for (std::size_t i = 0; i < semaphores.size(); ++i) {
    if (semaphores[i] == semaphore) return values[i];
  }
  return std::nullopt;
}

// Adds (semaphore, value) to a list, or raises the value already there: a wait as well as a signal on a
// timeline count for their largest value.
void add_point(std::vector<VkSemaphore>& semaphores, std::vector<std::uint64_t>& values,
               VkSemaphore semaphore, std::uint64_t value) {
  for (std::size_t i = 0; i < semaphores.size(); ++i) {
    if (semaphores[i] == semaphore) {
      values[i] = std::max(values[i], value);
      return;
    }
  }
  semaphores.push_back(semaphore);
  values.push_back(value);
}

}  // namespace

bool VkContext::joins(const Group& group, const Batched& entry) {
  // Another lane, a join (without commands), or a join group: a group of its own.
  if (group.lane != entry.lane || entry.recording == nullptr || group.count == 0) return false;
  // A wait the group does not satisfy itself (a semaphore from elsewhere, or a value beyond what it signals)
  // would open a group where the earlier recordings would wait for it too. The previous execution of the same
  // recording, signalled by a past submission, is merged.
  for (std::size_t i = entry.own_waits; i < entry.wait_semaphores.size(); ++i) {
    const auto value = signalled(group.signal_semaphores, group.signal_values, entry.wait_semaphores[i]);
    if (!value || *value < entry.wait_values[i]) return false;
  }
  return true;
}

void VkContext::merge(Group& group, const Batched& entry) {
  // The count of command buffers: a join has none.
  const std::size_t buffers = entry.recording != nullptr ? 1 : 0;
  for (std::size_t i = 0; i < entry.wait_semaphores.size(); ++i) {
    // Signalled by the group: the submission order and the final barrier of each recording already order this
    // one after; waiting would block, the signal coming at the end.
    const auto value = signalled(group.signal_semaphores, group.signal_values, entry.wait_semaphores[i]);
    if (value && *value >= entry.wait_values[i]) continue;
    add_point(group.wait_semaphores, group.wait_values, entry.wait_semaphores[i], entry.wait_values[i]);
  }
  for (std::size_t i = 0; i < entry.signal_semaphores.size(); ++i)
    add_point(group.signal_semaphores, group.signal_values, entry.signal_semaphores[i],
              entry.signal_values[i]);
  group.count += buffers;
}

// --- Flushing the groups ---

Done VkContext::flush() {
  if (batched_ == 0) return {};
  batch_buffers_.resize(batched_);
  std::size_t groups = 0;
  std::size_t buffers = 0;
  for (std::size_t k = 0; k < batched_; ++k) {
    const Batched& entry = batch_[k];
    if (entry.recording != nullptr) batch_buffers_[buffers] = entry.recording->command_buffer_;
    if (groups == 0 || !joins(batch_groups_[groups - 1], entry)) {
      if (groups == batch_groups_.size()) batch_groups_.emplace_back();
      Group& group = batch_groups_[groups++];
      group.lane = entry.lane;
      group.entry = k;
      group.first = buffers;
      group.count = 0;
      group.wait_semaphores.clear();
      group.wait_values.clear();
      group.signal_semaphores.clear();
      group.signal_values.clear();
    }
    merge(batch_groups_[groups - 1], entry);
    if (entry.recording != nullptr) ++buffers;
  }
  batch_timelines_.resize(groups);
  batch_infos_.resize(groups);
  for (std::size_t g = 0; g < groups; ++g) {
    Group& group = batch_groups_[g];
    group.stages.assign(group.wait_semaphores.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    batch_timelines_[g] = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = static_cast<std::uint32_t>(group.wait_values.size()),
        .pWaitSemaphoreValues = group.wait_values.data(),
        .signalSemaphoreValueCount = static_cast<std::uint32_t>(group.signal_values.size()),
        .pSignalSemaphoreValues = group.signal_values.data()};
    batch_infos_[g] = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                       .pNext = &batch_timelines_[g],
                       .waitSemaphoreCount = static_cast<std::uint32_t>(group.wait_semaphores.size()),
                       .pWaitSemaphores = group.wait_semaphores.data(),
                       .pWaitDstStageMask = group.stages.data(),
                       .commandBufferCount = static_cast<std::uint32_t>(group.count),
                       .pCommandBuffers = group.count > 0 ? &batch_buffers_[group.first] : nullptr,
                       .signalSemaphoreCount = static_cast<std::uint32_t>(group.signal_semaphores.size()),
                       .pSignalSemaphores = group.signal_semaphores.data()};
  }
  const std::size_t count = batched_;
  batched_ = 0;
  // A refusal cancels the submission: the batch empties, its signals go out without the command buffers
  // (recover_signals), and no recording destroyed afterwards stays in it.
  if (before_flush_) {
    if (auto refused = before_flush_(); !refused) {
      recover_signals(0, groups, count);
      return refused;
    }
  }
  // One vkQueueSubmit per run of groups of the same lane, in batch order: a signal always goes out before
  // another lane's wait on it.
  Done ok;
  for (std::size_t g = 0; g < groups && ok;) {
    std::size_t end = g + 1;
    while (end < groups && batch_groups_[end].lane == batch_groups_[g].lane) ++end;
    ok = queue_submit(std::span(batch_infos_).subspan(g, end - g), batch_groups_[g].lane);
    if (!ok) recover_signals(g, groups, count);
    g = end;
  }
  return ok;
}

void VkContext::recover_signals(std::size_t first, std::size_t groups, std::size_t count) {
  // A refused vkQueueSubmit signals nothing (except on device loss), but the values of this group and the
  // following ones are already promised: backend lanes, executions of recordings, semaphores of decoded
  // frames. Without them, every following submission would wait for good. The same waits and signals are
  // therefore sent again without command buffers: the work of this batch is lost, which the refusal tells the
  // caller, but the order of the timelines holds and what follows is not frozen.
  if (!lost()) {
    for (std::size_t g = first; g < groups; ++g) {
      batch_infos_[g].commandBufferCount = 0;
      batch_infos_[g].pCommandBuffers = nullptr;
    }
    Done sent;
    for (std::size_t g = first; g < groups && sent;) {
      std::size_t end = g + 1;
      while (end < groups && batch_groups_[end].lane == batch_groups_[g].lane) ++end;
      sent = queue_submit(std::span(batch_infos_).subspan(g, end - g), batch_groups_[g].lane);
      g = end;
    }
    if (sent) {
      log().error("submission refused: {} recordings lost, their signals sent without them",
                  count - batch_groups_[first].entry);
      return;
    }
    // Even the signals alone do not go out: nothing will send them any more. The context is taken as lost,
    // each following submission is refused at once instead of waiting for a value that is never signalled.
    mark_lost();
    log().error("submission refused, catch-up signals refused too: Vulkan context held as lost");
  }
  // Nothing has gone out since this group: its recordings and the following ones will not wait for executions
  // never submitted.
  for (std::size_t k = batch_groups_[first].entry; k < count; ++k) {
    if (batch_[k].recording != nullptr) --batch_[k].recording->submitted_;
  }
}

// --- Host-side wait and single execution ---

Done VkContext::wait_on_host(const TimelinePoint& point, std::chrono::nanoseconds timeout,
                             std::chrono::microseconds query_first) {
  if (point.semaphore == VK_NULL_HANDLE)
    return refuse(RefusalCode::InputMismatch, "wait for a null semaphore");
  if (auto ok = flush(); !ok) return ok;
  ++host_waits_;
  if (query_first.count() > 0) {
    const auto start = std::chrono::steady_clock::now();
    const auto until = start + query_first;
    while (true) {
      std::uint64_t current = 0;
      if (auto ok = observe(device_fn_.vkGetSemaphoreCounterValue(device_, point.semaphore, &current),
                            "vkGetSemaphoreCounterValue");
          !ok) {
        return ok;
      }
      if (current >= point.value) {
        note_wait(start);
        return {};
      }
      if (std::chrono::steady_clock::now() >= until) break;
      std::this_thread::yield();
    }
  }
  const VkSemaphoreWaitInfo wait{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                                 .semaphoreCount = 1,
                                 .pSemaphores = &point.semaphore,
                                 .pValues = &point.value};
  const auto nanoseconds = static_cast<std::uint64_t>(timeout.count() < 0 ? 0 : timeout.count());
  const auto since = std::chrono::steady_clock::now();
  auto done = observe(device_fn_.vkWaitSemaphores(device_, &wait, nanoseconds),
                      std::format("vkWaitSemaphores(value {})", point.value));
  if (done) note_wait(since);
  return done;
}

Done VkContext::run_once(const std::function<void(VkCommandBuffer)>& record) {
  if (auto ok = flush(); !ok) return ok;  // the copies see everything submitted before
  OnceBuffer once(device_fn_, device_, once_pool_);
  const VkCommandBufferAllocateInfo allocate{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                             .commandPool = once_pool_,
                                             .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                             .commandBufferCount = 1};
  if (auto ok = check(device_fn_.vkAllocateCommandBuffers(device_, &allocate, &once.buffer),
                      "vkAllocateCommandBuffers");
      !ok) {
    return ok;
  }
  const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                       .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
  if (auto ok = check(device_fn_.vkBeginCommandBuffer(once.buffer, &begin), "vkBeginCommandBuffer"); !ok)
    return ok;
  // The barriers are here and not with the callers: on entry, everything the GPU wrote before (and a reused
  // allocator range) is seen by the copy; on exit, what it writes is seen by the host (waiting for the
  // semaphore does not make it visible to the host, Vulkan specification, "Fences") and by the following
  // work. Outside read-back, a global barrier costs nothing.
  const VkMemoryBarrier enter{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                              .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                              .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
  device_fn_.vkCmdPipelineBarrier(once.buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &enter, 0, nullptr, 0, nullptr);
  record(once.buffer);
  const VkMemoryBarrier leave{
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
  device_fn_.vkCmdPipelineBarrier(once.buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                  VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                                  &leave, 0, nullptr, 0, nullptr);
  if (auto ok = check(device_fn_.vkEndCommandBuffer(once.buffer), "vkEndCommandBuffer"); !ok) return ok;

  const std::uint64_t value = ++once_count_;
  // After everything the other lanes have submitted, as on a single queue.
  std::vector<VkSemaphore> waits;
  std::vector<std::uint64_t> wait_values;
  for (std::size_t lane = 1; lane < last_submitted_.size(); ++lane) {
    if (last_submitted_[lane].semaphore == VK_NULL_HANDLE) continue;
    waits.push_back(last_submitted_[lane].semaphore);
    wait_values.push_back(last_submitted_[lane].value);
  }
  const std::vector<VkPipelineStageFlags> stages(waits.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  const VkTimelineSemaphoreSubmitInfo timeline{
      .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
      .waitSemaphoreValueCount = static_cast<std::uint32_t>(wait_values.size()),
      .pWaitSemaphoreValues = wait_values.data(),
      .signalSemaphoreValueCount = 1,
      .pSignalSemaphoreValues = &value};
  const VkSubmitInfo info{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                          .pNext = &timeline,
                          .waitSemaphoreCount = static_cast<std::uint32_t>(waits.size()),
                          .pWaitSemaphores = waits.data(),
                          .pWaitDstStageMask = stages.data(),
                          .commandBufferCount = 1,
                          .pCommandBuffers = &once.buffer,
                          .signalSemaphoreCount = 1,
                          .pSignalSemaphores = &once_done_};
  if (auto ok = queue_submit(std::span(&info, 1)); !ok) return ok;
  once.pending = true;
  if (auto ok = wait_on_host({.semaphore = once_done_, .value = value}); !ok) {
    // The copy may still be in flight: like a settle waited in vain, the GPU is taken as stuck, so that the
    // caller's staging buffer and the pool outlive it.
    if (!lost()) {
      if (!stalled())
        log().error("host copy: the GPU did not reach value {} ({}); its resources stay in place", value,
                    ok.error().detail);
      take_as_stuck();
    }
    return ok;
  }
  once.pending = false;
  return {};
}

}  // namespace kirari::gpu::vk
