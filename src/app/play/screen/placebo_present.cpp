// The presentation feedback's extensions, features and capabilities (interface in placebo_present.h).
#include "app/play/screen/placebo_present.h"

#include <cstdint>
#include <cstring>
#include <format>
#include <string>
#include <string_view>
#include <vector>

#include <spdlog/spdlog.h>

#include "app/play/ui/visible_error.h"

namespace kirari::app::play {
namespace {

bool enabled(pl_vulkan vk, const char* extension) {
  for (int i = 0; i < vk->num_extensions; ++i) {
    if (std::string_view(vk->extensions[i]) == extension) return true;
  }
  return false;
}

// The structure of type `type` in the chain of enabled features, or nullptr.
const VkBaseInStructure* find_feature(const VkPhysicalDeviceFeatures2* features, VkStructureType type) {
  for (auto* s = reinterpret_cast<const VkBaseInStructure*>(features); s != nullptr; s = s->pNext) {
    if (s->sType == type) return s;
  }
  return nullptr;
}

}  // namespace

std::vector<const char*> present_extensions(PresentWanted wanted) {
  std::vector<const char*> out;
  if (wanted == PresentWanted::Open || wanted == PresentWanted::Wayland) return out;
#if defined(VK_KHR_present_id2) && defined(VK_KHR_present_wait2) && defined(VK_EXT_present_timing)
  out.push_back(VK_KHR_PRESENT_ID_2_EXTENSION_NAME);
  out.push_back(VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME);
  // Also for wait: without wp_presentation (Windows, X11), present timing is its timestamping level.
  out.push_back(VK_EXT_PRESENT_TIMING_EXTENSION_NAME);
#endif
#ifdef VK_KHR_calibrated_timestamps
  out.push_back(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
#endif
  return out;
}

PresentCaps read_present_caps(pl_vulkan vk, VkSurfaceKHR surface) {
  PresentCaps caps;
#if defined(VK_KHR_present_id2) && defined(VK_KHR_present_wait2) && defined(VK_EXT_present_timing)
  // The device: extension and feature enabled.
  const auto* id2 = reinterpret_cast<const VkPhysicalDevicePresentId2FeaturesKHR*>(
      find_feature(vk->features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR));
  const auto* wait2 = reinterpret_cast<const VkPhysicalDevicePresentWait2FeaturesKHR*>(
      find_feature(vk->features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR));
  const auto* timing = reinterpret_cast<const VkPhysicalDevicePresentTimingFeaturesEXT*>(
      find_feature(vk->features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT));
  const bool dev_id2 = enabled(vk, VK_KHR_PRESENT_ID_2_EXTENSION_NAME) && id2 != nullptr && id2->presentId2;
  const bool dev_wait2 =
      enabled(vk, VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME) && wait2 != nullptr && wait2->presentWait2;
  const bool dev_timing =
      enabled(vk, VK_EXT_PRESENT_TIMING_EXTENSION_NAME) && timing != nullptr && timing->presentTiming;
  const bool dev_absolute = dev_timing && timing->presentAtAbsoluteTime;
  // The surface: vkGetPhysicalDeviceSurfaceCapabilities2KHR (VK_KHR_get_surface_capabilities2, which
  // libplacebo enables on the instance).
  const auto caps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR>(
      vk->get_proc_addr(vk->instance, "vkGetPhysicalDeviceSurfaceCapabilities2KHR"));
  if (caps2 != nullptr && surface != VK_NULL_HANDLE) {
    VkPresentTimingSurfaceCapabilitiesEXT surf_timing{
        .sType = VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT};
    VkSurfaceCapabilitiesPresentWait2KHR surf_wait2{
        .sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR,
        .pNext = dev_timing ? &surf_timing : nullptr};
    VkSurfaceCapabilitiesPresentId2KHR surf_id2{
        .sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR, .pNext = &surf_wait2};
    VkSurfaceCapabilities2KHR out{.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR, .pNext = &surf_id2};
    const VkPhysicalDeviceSurfaceInfo2KHR info{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
                                               .surface = surface};
    if (caps2(vk->phys_device, &info, &out) == VK_SUCCESS) {
      caps.present_id2 = dev_id2 && surf_id2.presentId2Supported;
      caps.present_wait2 = dev_wait2 && surf_wait2.presentWait2Supported;
      caps.timing = dev_timing && surf_timing.presentTimingSupported;
      caps.timing_absolute = dev_absolute && surf_timing.presentAtAbsoluteTimeSupported;
      caps.present_stages = caps.timing ? surf_timing.presentStageQueries : 0;
    }
  }
#endif
#ifdef VK_KHR_calibrated_timestamps
  caps.calibrated = enabled(vk, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
#endif
  return caps;
}

VkSwapchainCreateFlagsKHR present_flags(PresentLevel level, const PresentCaps& caps) {
  VkSwapchainCreateFlagsKHR flags = 0;
#if defined(VK_KHR_present_id2) && defined(VK_KHR_present_wait2) && defined(VK_EXT_present_timing)
  if (level == PresentLevel::Open || level == PresentLevel::Wayland) return 0;
  if (caps.present_id2) flags |= VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR;
  if (caps.present_wait2) flags |= VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR;
  if (level == PresentLevel::Timing || level == PresentLevel::TimingAbsolute)
    flags |= VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;
#else
  (void)level;
  (void)caps;
#endif
  return flags;
}

// The colour spaces the surface offers: says, in the log, whether an HDR screen can receive HDR10
// (A2B10G10R10 + HDR10_ST2084) or whether the driver only offers sRGB.
bool surface_offers_hdr10(spdlog::logger& log, pl_vulkan vk, VkSurfaceKHR surface) {
  const auto formats_of = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceFormatsKHR>(
      vk->get_proc_addr(vk->instance, "vkGetPhysicalDeviceSurfaceFormatsKHR"));
  if (formats_of == nullptr || surface == VK_NULL_HANDLE) return false;
  std::uint32_t count = 0;
  if (formats_of(vk->phys_device, surface, &count, nullptr) != VK_SUCCESS || count == 0) return false;
  std::vector<VkSurfaceFormatKHR> formats(count);
  if (formats_of(vk->phys_device, surface, &count, formats.data()) != VK_SUCCESS) return false;
  std::string text;
  bool hdr10 = false;
  for (const VkSurfaceFormatKHR& format : formats) {
    hdr10 = hdr10 || format.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT;
    text += std::format(" [format {} space {}]", static_cast<int>(format.format),
                        static_cast<int>(format.colorSpace));
  }
  log.info("Vulkan surface: {} configurations, HDR10 (ST2084) {}{}",
           formats.size(),  // i18n-ok: log
           hdr10 ? "offered" : "missing", text);
  return hdr10;
}

// The chosen level and what allowed it, in the log.
void log_present_level(spdlog::logger& log, PresentLevel level, const PresentCaps& c) {
  log.info(
      "presentation: level {} (present_id2 {}, present_wait2 {}, present timing {}, "  // i18n-ok: log
      "absolute date {}, calibrated timestamps {}, wp_presentation {})",
      name(level), c.present_id2, c.present_wait2, c.timing, c.timing_absolute, c.calibrated,
      c.wayland_presentation);
}

std::optional<Refusal> unshown_refusal(VkResult refused, bool lasting) {
  if (refused == VK_ERROR_DEVICE_LOST)
    return Refusal{RefusalCode::DeviceLost, "vkQueuePresentKHR: the screen's Vulkan device is lost"};
  if (!lasting) return std::nullopt;
  switch (refused) {
    case VK_SUCCESS:
    case VK_ERROR_SURFACE_LOST_KHR:
    case VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT:
      // The key says the screen, not the card; the path stays that of a loss (relaunch that recreates).
      return Refusal{.code = RefusalCode::DeviceLost,
                     .detail = "window surface lost (screen unplugged or output destroyed)",
                     .key = std::string(kSurfaceLostKey)};
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:
      return Refusal{RefusalCode::GpuMemoryExhausted, "vkQueuePresentKHR: VK_ERROR_OUT_OF_DEVICE_MEMORY"};
    default:
      return Refusal{RefusalCode::VendorCallFailed,
                     std::format("vkQueuePresentKHR (VkResult {})", static_cast<int>(refused))};
  }
}

bool driver_lost_device(VkInstance instance, VkDevice device, PFN_vkGetInstanceProcAddr get_proc_addr) {
  if (device == VK_NULL_HANDLE || get_proc_addr == nullptr) return false;
  const auto device_proc =
      reinterpret_cast<PFN_vkGetDeviceProcAddr>(get_proc_addr(instance, "vkGetDeviceProcAddr"));
  if (device_proc == nullptr) return false;
  const auto create = reinterpret_cast<PFN_vkCreateSemaphore>(device_proc(device, "vkCreateSemaphore"));
  const auto destroy = reinterpret_cast<PFN_vkDestroySemaphore>(device_proc(device, "vkDestroySemaphore"));
  const auto counter =
      reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(device_proc(device, "vkGetSemaphoreCounterValue"));
  const auto wait = reinterpret_cast<PFN_vkWaitSemaphores>(device_proc(device, "vkWaitSemaphores"));
  if (create == nullptr || destroy == nullptr || counter == nullptr || wait == nullptr) return false;
  const VkSemaphoreTypeCreateInfo type{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                                       .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
                                       .initialValue = 0};
  const VkSemaphoreCreateInfo info{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type};
  VkSemaphore asked = VK_NULL_HANDLE;
  if (const VkResult made = create(device, &info, nullptr, &asked); made != VK_SUCCESS)
    return made == VK_ERROR_DEVICE_LOST;
  std::uint64_t value = 0;
  bool lost = counter(device, asked, &value) == VK_ERROR_DEVICE_LOST;
  if (!lost) {
    // Already reached: returns at once. A driver may say the loss to a wait and not to a reading.
    const VkSemaphoreWaitInfo reached{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                                      .semaphoreCount = 1,
                                      .pSemaphores = &asked,
                                      .pValues = &value};
    lost = wait(device, &reached, 0) == VK_ERROR_DEVICE_LOST;
  }
  destroy(device, asked, nullptr);
  return lost;
}

}  // namespace kirari::app::play
