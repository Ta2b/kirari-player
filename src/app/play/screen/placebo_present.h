// What placebo_open.cpp asks of Vulkan for the presentation feedback and what it reads back: the extensions
// and features of present_id2, present_wait2, present_timing and calibrated timestamps, the surface's
// capabilities, the swapchain's flags. The choice itself is pure (present_level.h). Nothing is requested with
// --present=open: the device is created without them. And what an image that did not reach the screen means.
#pragma once

#include <optional>
#include <vector>

#include <libplacebo/vulkan.h>

#include "app/play/session/present_level.h"
#include "core/types.h"

namespace spdlog {
class logger;
}

namespace kirari::app::play {

// The presentation features to chain before `next` (VkPhysicalDeviceFeatures2::pNext); libplacebo only
// enables those the device has. Empty (head() returns next) with Vulkan headers that do not know them.
struct PresentFeatures {
#if defined(VK_KHR_present_id2) && defined(VK_KHR_present_wait2) && defined(VK_EXT_present_timing)
  VkPhysicalDevicePresentTimingFeaturesEXT timing{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT,
      .presentTiming = VK_TRUE,
      .presentAtAbsoluteTime = VK_TRUE};
  VkPhysicalDevicePresentWait2FeaturesKHR wait2{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR, .presentWait2 = VK_TRUE};
  VkPhysicalDevicePresentId2FeaturesKHR id2{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR, .presentId2 = VK_TRUE};
  void* head(void* next) {
    id2.pNext = next;
    wait2.pNext = &id2;
    timing.pNext = &wait2;
    return &timing;
  }
#else
  void* head(void* next) { return next; }
#endif
};

// The extra presentation extensions requested (none with --present=open).
std::vector<const char*> present_extensions(PresentWanted wanted);

// What the device enabled and what the surface offers.
PresentCaps read_present_caps(pl_vulkan vk, VkSurfaceKHR surface);

// The swapchain's creation flags at the chosen level (0 at Open and Wayland).
VkSwapchainCreateFlagsKHR present_flags(PresentLevel level, const PresentCaps& caps);

// Does the surface offer HDR10? Its colour formats go in the log.
bool surface_offers_hdr10(spdlog::logger& log, pl_vulkan vk, VkSurfaceKHR surface);
// The capabilities behind the chosen level, in the log.
void log_present_level(spdlog::logger& log, PresentLevel level, const PresentCaps& caps);

// An image that did not reach the screen: refused is the answer of vkQueuePresentKHR, VK_SUCCESS for an image
// that was not acquired. lasting: no image has been presented for kLostSurfaceUs (AcquireStreak). Nothing:
// this image alone is lost, the next one is tried. A lost device is said at once. A refusal that lasts is a
// lost surface, which the relaunch creates again, or the driver's own (its memory, an internal error), which
// lightens the chain (display_retreats). Pure.
std::optional<Refusal> unshown_refusal(VkResult refused, bool lasting);

// Does the driver say the device lost? libplacebo only marks its own lost on a refused submission, and an
// image that is not acquired submits nothing: asked when an image is not shown, of a semaphore of its own
// (the home screen has no ring). False too when nothing can be asked.
bool driver_lost_device(VkInstance instance, VkDevice device, PFN_vkGetInstanceProcAddr get_proc_addr);

}  // namespace kirari::app::play
