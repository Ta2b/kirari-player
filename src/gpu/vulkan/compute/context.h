// Vulkan compute context: a device, its compute queue and its function tables. Two modes. Adopt someone
// else's device (libplacebo in playback): the context then only destroys what it created itself. Create its
// own device (tests, tools, bench). A context belongs to the thread that uses it; it is neither copied nor
// moved.
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/compute/caps.h"
#include "gpu/vulkan/compute/destroyed_log.h"
#include "gpu/vulkan/compute/functions.h"
#include "gpu/vulkan/compute/library.h"
#include "gpu/vulkan/compute/refuse.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace spdlog {
class logger;
}  // namespace spdlog

namespace kirari::gpu::vk {

class Recording;

// Polling before the blocking wait on a measurement read by the host (VkContext::wait_on_host), the same
// duration as the CUDA lane (lanes.cpp).
inline constexpr auto kQueryBeforeWait = std::chrono::microseconds(200);

// A device to create. End-of-life timeout (VkContext::settle): at least kSettleFloor, and kSettleFactor times
// the longest successful host wait so far, without exceeding kSettleCeiling: a slow GPU is not taken as stuck
// by a timeout made for a fast GPU.
inline constexpr std::chrono::milliseconds kSettleFloor{3000};
inline constexpr std::chrono::milliseconds kSettleCeiling{30000};
inline constexpr int kSettleFactor = 8;

struct CreateOptions {
  // Loader: this vkGetInstanceProcAddr if given, otherwise the library library, otherwise the system loader.
  PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
  std::optional<std::filesystem::path> library;
  std::optional<DeviceUuid> device;     // chosen by UUID; by default the first one enumerated
  std::vector<std::string> extensions;  // device extensions required in addition
  // VK_LAYER_KHRONOS_validation layer; refusal FeatureUnavailable if it is missing. Its messages (warnings
  // and errors, through the loader's VK_EXT_debug_utils) go to the log and to validation_sink if given, with
  // error for an error, from any thread; without VK_EXT_debug_utils, the layer writes to its standard output.
  bool validation = false;
  std::function<void(bool error, std::string_view message)> validation_sink;
  // VK_KHR_cooperative_matrix and the Vulkan memory model, enabled if the device has both;
  // caps().enabled.cooperative_matrix says whether they are.
  bool cooperative_matrix = false;
  // Tests: on a single-queue device, the extra lanes reuse the main queue (same execution order, but all the
  // lane logic is exercised).
  bool alias_lanes = false;
  // Benches: the main queue imposed (family, index), without extra lanes, to compare the queues of the same
  // device; refusal if the family does not compute or does not have that index.
  struct Queue {
    std::uint32_t family = 0;
    std::uint32_t index = 0;
  };
  std::optional<Queue> queue;
  // Minimum end-of-life timeout (settle); it grows with the longest successful wait.
  std::chrono::milliseconds settle_floor = kSettleFloor;
};

// An existing device. The fields mirror those of pl_vulkan.
struct AdoptedDevice {
  PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  std::uint32_t api_version = 0;  // VkApplicationInfo.apiVersion of the instance
  std::uint32_t queue_family = 0;
  std::uint32_t queue_index = 0;
  // Other queues of the same family, ours alone (no lock): the extra compute lanes (VkContext::queue_lanes,
  // gpu/lanes.h). Empty: a single lane.
  std::vector<std::uint32_t> lane_queue_indices;
  const VkPhysicalDeviceFeatures2* features = nullptr;  // the chain passed to vkCreateDevice
  std::vector<std::string> extensions;                  // extensions enabled on the VkDevice
  // Exclusive access to the shared queue (pl_vulkan.lock_queue and unlock_queue); empty when the queue is
  // ours alone.
  std::function<void()> lock_queue;
  std::function<void()> unlock_queue;
};

// What the VK_EXT_debug_utils callback receives: the log and the relay of CreateOptions.
struct ValidationRelay {
  std::shared_ptr<spdlog::logger> log;
  std::function<void(bool error, std::string_view message)> sink;
};

// A value of a timeline semaphore: what a submission waits for or signals.
struct TimelinePoint {
  VkSemaphore semaphore = VK_NULL_HANDLE;
  std::uint64_t value = 0;
};

class VkContext {
 public:
  // Refusal: LibraryUnavailable (loader or function missing), DeviceUnavailable (no driver, no device, UUID
  // not found, no compute queue), FeatureUnavailable (Vulkan < 1.2, timeline semaphores, extension or
  // validation layer missing), VulkanCallFailed.
  static std::expected<std::unique_ptr<VkContext>, Refusal> create(const CreateOptions& options = {});
  static std::expected<std::unique_ptr<VkContext>, Refusal> adopt(AdoptedDevice adopted);

  VkContext(const VkContext&) = delete;
  VkContext& operator=(const VkContext&) = delete;
  VkContext(VkContext&&) = delete;
  VkContext& operator=(VkContext&&) = delete;
  ~VkContext();

  const InstanceFunctions& instance_functions() const { return instance_fn_; }
  const DeviceFunctions& fn() const { return device_fn_; }
  PFN_vkGetInstanceProcAddr get_instance_proc_addr() const { return get_instance_proc_addr_; }
  VkInstance instance() const { return instance_; }
  VkPhysicalDevice physical_device() const { return physical_device_; }
  VkDevice device() const { return device_; }
  VkQueue queue() const { return queue_; }
  // Queues to submit on: 1 + the queues of the extra lanes (lane_queue_indices, or those created with the
  // device). Lane 0 is queue().
  std::size_t queue_lanes() const { return lane_queues_.size() + 1; }
  std::uint32_t queue_family() const { return queue_family_; }
  std::uint32_t queue_index() const { return queue_index_; }
  const DeviceCaps& caps() const { return caps_; }
  const DeviceUuid& uuid() const { return caps_.uuid; }
  bool owns_device() const { return owns_device_; }
  spdlog::logger& log() const { return *log_; }
  // The destroyed buffers and images (destroyed_log.h): each destruction is noted there.
  DestroyedLog& destroyed() const { return destroyed_; }

  // Submits the recording on the compute queue: it waits for waits on the GPU and signals signals. Its
  // successive executions chain on the GPU, without a host wait.
  Done submit(Recording& recording, std::span<const TimelinePoint> waits = {},
              std::span<const TimelinePoint> signals = {});

  // Like submit, but the recording joins a batch that flush() submits with a single vkQueueSubmit (one
  // submission per frame rather than one per kernel). submit, run_once, wait_on_host and the destruction of a
  // recording empty the batch first: the order of submissions stays that of the calls, and no wait bears on
  // work never submitted. A semaphore read outside the context (another queue, another API) is only reliable
  // after flush().
  //
  // Within the batch, consecutive recordings share a VkSubmitInfo: the submission order and the final barrier
  // of each already order the next one after it, so a wait on a point the group signals is omitted, and the
  // group's signals go out at its end (the largest value per semaphore). A wait from elsewhere (ring slot,
  // decoded frame, host signal) opens a group: the recordings before it do not wait for it.
  Done enqueue(Recording& recording, std::span<const TimelinePoint> waits = {},
               std::span<const TimelinePoint> signals = {});
  // The same on the queue of lane lane (< queue_lanes()). Batches of different lanes are only ordered by
  // their semaphores; within a lane, as on a single queue.
  Done enqueue(Recording& recording, std::span<const TimelinePoint> waits,
               std::span<const TimelinePoint> signals, std::size_t lane);
  // A submission without commands on lane lane: it waits for waits and signals signals (the join of the
  // lanes, Backend::signal).
  Done enqueue_join(std::span<const TimelinePoint> waits, std::span<const TimelinePoint> signals,
                    std::size_t lane);
  Done flush();
  // Called at the start of flush() when the batch is not empty, on the context's thread: wait for what the
  // host is still writing for this batch on another thread (frame uploads), before vkQueueSubmit makes those
  // writes visible to the device (ordering guarantee of host writes: those before the submission). A refusal
  // cancels the submission. A single callback; empty to remove it.
  void before_flush(std::function<Done()> hook) { before_flush_ = std::move(hook); }
  // Tests: the next count vkQueueSubmit calls return VK_ERROR_OUT_OF_DEVICE_MEMORY without submitting
  // anything, like a card briefly out of memory.
  void fail_next_submits(std::uint32_t count) { failing_submits_ = count; }
  std::uint64_t queue_submits() const { return queue_submits_; }  // calls to vkQueueSubmit
  std::uint64_t submit_infos() const { return submit_infos_; }    // VkSubmitInfo submitted, all calls

  // Host wait on a value (tests, tools, host upload and read-back); each call counts in host_waits.
  // query_first: the value first polled for at most this duration, then the blocking wait, like
  // CudaBackend::wait_event (kQueryBeforeWait: a short measurement is often finished before the blocked
  // thread wakes up). Refusal VulkanCallFailed when the timeout is exceeded or the device is lost.
  Done wait_on_host(const TimelinePoint& point, std::chrono::nanoseconds timeout = std::chrono::seconds(10),
                    std::chrono::microseconds query_first = std::chrono::microseconds(0));
  std::uint64_t host_waits() const { return host_waits_; }

  // Records, submits and waits on the host for a disposable command buffer: host upload and read-back, image
  // transitions at creation. Counts one host wait. Surrounds record with two global barriers: the caller only
  // places some to change an image's layout.
  Done run_once(const std::function<void(VkCommandBuffer)>& record);

  // End of life of a resource the GPU may still be reading (tensor, recording): waits at most
  // settle_timeout() for point to be reached; without a point, the last submission of the queue, whose signal
  // covers everything before it. False if the wait fails or exceeds the timeout: the GPU is taken as stuck,
  // the following ends of life no longer wait, and the caller leaks its resource rather than giving it back
  // to a GPU that is still reading it. The stuck GPU is rearmed, without waiting, by the first end of life
  // that finds everything submitted before the last failed one done: its own points alone would let the
  // resources of the submissions still running be destroyed, since those only look at stalled().
  std::chrono::nanoseconds settle_timeout() const;
  bool settle(std::optional<TimelinePoint> point = std::nullopt);
  // The same for several points (the last submission of each lane): all reached.
  bool settle(std::span<const TimelinePoint> points);
  // The end of everything submitted, however slow the GPU: only a lost device cuts it short. Before what the
  // GPU writes goes with an owner who does not see stalled() (the ring of the screen, at the end of a chain).
  void drain();
  // A destroyed semaphore (TimelineSemaphore): the last submission that signalled it is forgotten.
  void forget(VkSemaphore semaphore) const {
    for (TimelinePoint& point : last_submitted_)
      if (point.semaphore == semaphore) point = {};
  }
  bool stalled() const { return stalled_.load(std::memory_order_acquire); }
  // An object that a GPU taken as stuck does not let be destroyed (pipelines, modules, caches: a recording
  // may still use them): its destruction is deferred until the GPU catches up with every submission, or to
  // the end of a context that owns its device, after waiting for it.
  // On a GPU that stays stuck, the context destroys nothing either and the end of the process gives
  // everything back.
  void retire(std::function<void()> destroy) const;
  std::size_t retired() const;
  // A rearmed stall whose points cover every lane's last submission: the retired objects are destroyed then
  // (queue.cpp), on an adopted device too.
  bool reaches_all_lanes(std::span<const TimelinePoint> points) const;
  void drain_retired() const;
  // Device lost: a call returned VK_ERROR_DEVICE_LOST. No more submissions go out, each is refused as
  // DeviceLost; only a new context (restarting the player) gets out of it. Safe from any thread.
  bool lost() const { return lost_.load(std::memory_order_acquire); }
  void mark_lost() const { lost_.store(true, std::memory_order_release); }
  // The refusal of check(), the device noted as lost on the way when that is the case.
  Done observe(VkResult result, std::string_view call) const {
    if (result == VK_ERROR_DEVICE_LOST) mark_lost();
    return check(result, call);
  }

 private:
  VkContext() = default;
  Done create_instance(const CreateOptions& options);
  Done create_device(const CreateOptions& options);
  Done finish_setup();  // queue, internal tools, log
  Done queue_submit(std::span<const VkSubmitInfo> infos, std::size_t lane = 0);
  // After a vkQueueSubmit refused at group first of a batch of groups groups and count entries: resubmits the
  // promised signals without their command buffers, or takes the context as lost (queue.cpp).
  void recover_signals(std::size_t first, std::size_t groups, std::size_t count);

  // A submission of the batch, its arrays reused from one batch to the next.
  struct Batched {
    Recording* recording = nullptr;  // null: a join, without commands (enqueue_join)
    std::size_t lane = 0;
    std::vector<VkSemaphore> wait_semaphores;
    std::vector<std::uint64_t> wait_values;
    std::size_t own_waits = 0;  // the first waits: the previous execution of the same recording
    std::vector<VkSemaphore> signal_semaphores;
    std::vector<std::uint64_t> signal_values;
  };
  // A VkSubmitInfo of the batch: consecutive submissions, their waits and signals merged.
  struct Group {
    std::size_t lane = 0;
    std::size_t entry = 0;  // first entry of the batch
    std::size_t first = 0;  // in batch_buffers_
    std::size_t count = 0;
    std::vector<VkSemaphore> wait_semaphores;
    std::vector<std::uint64_t> wait_values;
    std::vector<VkPipelineStageFlags> stages;
    std::vector<VkSemaphore> signal_semaphores;
    std::vector<std::uint64_t> signal_values;
  };
  static bool joins(const Group& group, const Batched& entry);
  static void merge(Group& group, const Batched& entry);

  std::optional<VulkanLibrary> library_;
  PFN_vkGetInstanceProcAddr get_instance_proc_addr_ = nullptr;
  InstanceFunctions instance_fn_;
  DeviceFunctions device_fn_;
  VkInstance instance_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  std::uint32_t queue_family_ = 0;
  std::uint32_t queue_index_ = 0;
  std::vector<std::uint32_t> lane_indices_;  // queues of the extra lanes
  std::vector<VkQueue> lane_queues_;
  bool owns_instance_ = false;
  bool owns_device_ = false;
  // Validation layer requested: its callback, destroyed before the instance.
  std::unique_ptr<ValidationRelay> validation_;
  VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
  PFN_vkDestroyDebugUtilsMessengerEXT destroy_messenger_ = nullptr;
  std::function<void()> lock_queue_;
  std::function<void()> unlock_queue_;
  DeviceCaps caps_;
  // run_once tools: a disposable pool and a semaphore that counts its executions.
  VkCommandPool once_pool_ = VK_NULL_HANDLE;
  VkSemaphore once_done_ = VK_NULL_HANDLE;
  std::uint64_t once_count_ = 0;
  std::uint64_t host_waits_ = 0;
  std::uint64_t queue_submits_ = 0;
  std::uint32_t failing_submits_ = 0;  // fail_next_submits
  std::uint64_t submit_infos_ = 0;
  std::vector<Batched> batch_;
  std::size_t batched_ = 0;  // pending entries of batch_
  std::function<Done()> before_flush_;
  std::vector<Group> batch_groups_;
  std::vector<VkTimelineSemaphoreSubmitInfo> batch_timelines_;
  std::vector<VkSubmitInfo> batch_infos_;
  std::vector<VkCommandBuffer> batch_buffers_;
  // Per lane: the first signal of the last submission. mutable: a destroyed semaphore removes itself from it
  // (forget), settle no longer waits for it.
  mutable std::vector<TimelinePoint> last_submitted_ = std::vector<TimelinePoint>(1);
  mutable std::mutex retired_mutex_;
  mutable std::vector<std::function<void()>> retired_;
  std::atomic<bool> stalled_{false};  // an end of life waited in vain: none waits any more
  // Per lane, the last submission at the last wait in vain: the GPU is rearmed once all are reached.
  std::vector<TimelinePoint> stalled_on_;
  void take_as_stuck();
  VkResult wait_points(std::span<const TimelinePoint> points, std::chrono::nanoseconds timeout) const;
  std::chrono::milliseconds settle_floor_ = kSettleFloor;
  std::atomic<std::int64_t> longest_wait_ns_{0};  // the longest successful host wait
  void note_wait(std::chrono::steady_clock::time_point since);
  mutable std::atomic<bool> lost_{false};
  mutable DestroyedLog destroyed_;
  std::shared_ptr<spdlog::logger> log_;
};

}  // namespace kirari::gpu::vk
