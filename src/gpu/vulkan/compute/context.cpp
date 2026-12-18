// Adoption of an existing device, settings common to both modes and destruction. The creation of an own
// device is in context_create.cpp, submission in queue.cpp.
#include "gpu/vulkan/compute/context.h"

#include <algorithm>
#include <format>
#include <utility>
#include <vector>

#include <spdlog/logger.h>

#include "gpu/vulkan/compute/log.h"
#include "gpu/vulkan/compute/sync.h"

namespace kirari::gpu::vk {
namespace {

std::string version_text(std::uint32_t version) {
  return std::format("{}.{}", VK_API_VERSION_MAJOR(version), VK_API_VERSION_MINOR(version));
}

// The adopted family exists, does compute and has this queue.
Done check_queue(const InstanceFunctions& fn, VkPhysicalDevice device, std::uint32_t family,
                 std::uint32_t index) {
  std::uint32_t count = 0;
  fn.vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  fn.vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
  if (family >= count) {
    return refuse(RefusalCode::DeviceUnavailable,
                  std::format("famille de files {} adoptée, l'appareil en a {}", family, count));
  }
  const VkQueueFamilyProperties& props = families[family];
  if ((props.queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) {
    return refuse(RefusalCode::DeviceUnavailable,
                  std::format("la famille de files {} ne calcule pas", family));
  }
  if (index >= props.queueCount) {
    return refuse(RefusalCode::DeviceUnavailable,
                  std::format("file {} adoptée, la famille {} en a {}", index, family, props.queueCount));
  }
  return {};
}

}  // namespace

std::expected<std::unique_ptr<VkContext>, Refusal> VkContext::adopt(AdoptedDevice adopted) {
  if (adopted.get_instance_proc_addr == nullptr || adopted.instance == VK_NULL_HANDLE ||
      adopted.physical_device == VK_NULL_HANDLE || adopted.device == VK_NULL_HANDLE) {
    return refuse(
        RefusalCode::DeviceUnavailable,
        "appareil adopté incomplet : vkGetInstanceProcAddr, instance, appareil physique et VkDevice "
        "sont obligatoires");
  }
  if (adopted.api_version < kMinApiVersion) {
    return refuse(RefusalCode::FeatureUnavailable,
                  std::format("instance adoptée en Vulkan {}, {} au moins", version_text(adopted.api_version),
                              version_text(kMinApiVersion)));
  }
  std::unique_ptr<VkContext> ctx(new VkContext());
  ctx->get_instance_proc_addr_ = adopted.get_instance_proc_addr;
  ctx->instance_ = adopted.instance;
  ctx->physical_device_ = adopted.physical_device;
  ctx->device_ = adopted.device;
  ctx->queue_family_ = adopted.queue_family;
  ctx->queue_index_ = adopted.queue_index;
  ctx->lane_indices_ = std::move(adopted.lane_queue_indices);
  ctx->lock_queue_ = std::move(adopted.lock_queue);
  ctx->unlock_queue_ = std::move(adopted.unlock_queue);

  auto instance_fn = load_instance(ctx->get_instance_proc_addr_, ctx->instance_);
  if (!instance_fn) return std::unexpected(instance_fn.error());
  ctx->instance_fn_ = *instance_fn;
  auto device_fn = load_device(ctx->instance_fn_, ctx->device_);
  if (!device_fn) return std::unexpected(device_fn.error());
  ctx->device_fn_ = *device_fn;

  ctx->caps_ = probe_device(ctx->instance_fn_, ctx->physical_device_, adopted.api_version);
  if (ctx->caps_.api_version < kMinApiVersion) {
    return refuse(RefusalCode::FeatureUnavailable,
                  std::format("{} : Vulkan {}, {} au moins", ctx->caps_.device_name,
                              version_text(ctx->caps_.api_version), version_text(kMinApiVersion)));
  }
  ctx->caps_.enabled = features_from_chain(adopted.features);
  ctx->caps_.extensions = std::move(adopted.extensions);
  if (!ctx->caps_.enabled.timeline_semaphore) {
    return refuse(RefusalCode::FeatureUnavailable,
                  "timelineSemaphore n'est pas activé sur l'appareil adopté");
  }
  if (auto ok = check_queue(ctx->instance_fn_, ctx->physical_device_, ctx->queue_family_, ctx->queue_index_);
      !ok) {
    return std::unexpected(ok.error());
  }
  // A lane queue that is missing or equal to the main one: without it, one lane fewer.
  std::erase_if(ctx->lane_indices_, [&](std::uint32_t index) {
    return index == ctx->queue_index_ ||
           !check_queue(ctx->instance_fn_, ctx->physical_device_, ctx->queue_family_, index);
  });
  if (auto ok = ctx->finish_setup(); !ok) return std::unexpected(ok.error());
  ctx->log().info("appareil adopté : {}", describe(ctx->caps_));
  return ctx;
}

Done VkContext::finish_setup() {
  log_ = make_logger();
  device_fn_.vkGetDeviceQueue(device_, queue_family_, queue_index_, &queue_);
  for (const std::uint32_t index : lane_indices_) {
    VkQueue lane = VK_NULL_HANDLE;
    device_fn_.vkGetDeviceQueue(device_, queue_family_, index, &lane);
    if (lane != VK_NULL_HANDLE) lane_queues_.push_back(lane);
  }
  last_submitted_.assign(queue_lanes(), TimelinePoint{});
  const VkCommandPoolCreateInfo pool{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                     .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
                                     .queueFamilyIndex = queue_family_};
  if (auto ok =
          check(device_fn_.vkCreateCommandPool(device_, &pool, nullptr, &once_pool_), "vkCreateCommandPool");
      !ok) {
    return ok;
  }
  auto done = create_timeline(device_fn_, device_, 0);
  if (!done) return std::unexpected(done.error());
  once_done_ = *done;
  return {};
}

// An interrupted creation leaves null handles or unloaded functions: each destruction checks both.
void VkContext::retire(std::function<void()> destroy) const {
  const std::scoped_lock lock(retired_mutex_);
  retired_.push_back(std::move(destroy));
}

std::size_t VkContext::retired() const {
  const std::scoped_lock lock(retired_mutex_);
  return retired_.size();
}

VkContext::~VkContext() {
  const DeviceFunctions& f = device_fn_;
  if (device_ != VK_NULL_HANDLE) {
    // The last word on a stuck GPU: a check without waiting, which rearms it if it has finished since.
    if (stalled()) settle();
    const bool stalled_now = stalled();
    // run_once waits for each of its submissions: pool and semaphore are idle, except under a stuck GPU one
    // of whose waits failed; they then stay in place, like the device.
    if (!stalled_now) {
      if (once_done_ != VK_NULL_HANDLE) f.vkDestroySemaphore(device_, once_done_, nullptr);
      if (once_pool_ != VK_NULL_HANDLE) f.vkDestroyCommandPool(device_, once_pool_, nullptr);
    }
    // A stuck GPU (settle) is neither waited for nor destroyed: the end of the process gives it back.
    if (owns_device_ && f.vkDestroyDevice != nullptr && !stalled_now) {
      // End of life of the device: any work still submitted completes before its destruction.
      if (f.vkDeviceWaitIdle != nullptr) f.vkDeviceWaitIdle(device_);
      // The objects the stuck GPU had kept, now that it has given everything back: in reverse order.
      for (auto it = retired_.rbegin(); it != retired_.rend(); ++it) (*it)();
      retired_.clear();
      f.vkDestroyDevice(device_, nullptr);
    }
  }
  if (messenger_ != VK_NULL_HANDLE && destroy_messenger_ != nullptr) {
    destroy_messenger_(instance_, messenger_, nullptr);
  }
  if (owns_instance_ && instance_fn_.vkDestroyInstance != nullptr) {
    instance_fn_.vkDestroyInstance(instance_, nullptr);
  }
}

}  // namespace kirari::gpu::vk
