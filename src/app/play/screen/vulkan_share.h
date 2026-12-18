// The screen's Vulkan device lent to FFmpeg: an AVHWDeviceContext on libplacebo's instance, physical device
// and VkDevice, with its queues (graphics, compute, transfer, video) and its extensions. The Vulkan Video
// decoder decodes there frames that the Vulkan backend, which adopts the same device, reads in place
// (core/frame.h, VulkanImageAccess); the Vulkan Video encoder receives there the frames the export renders
// directly into their planes. Without this sharing, FFmpeg creates its own VkDevice and each frame goes back
// through host memory.
//
// FFmpeg only destroys the devices it created: this one stays libplacebo's, and the sharing must go before it
// (PlaceboScreen::Impl).
#pragma once

#include <expected>
#include <memory>

#include <libplacebo/vulkan.h>

#include "core/types.h"
#include "media/hw_api.h"

struct AVBufferRef;

namespace kirari::app::play {

// The video queue families the screen has libplacebo create in addition to its own
// (pl_vulkan_params::extra_queues): all their queues, without a pool or a place in pl_vulkan.queues.
inline constexpr VkQueueFlags kVideoQueueFlags =
    VK_QUEUE_VIDEO_DECODE_BIT_KHR | VK_QUEUE_VIDEO_ENCODE_BIT_KHR;

class VulkanShare final : public media::HwDeviceSource {
 public:
  // VendorCallFailed refusal: FFmpeg does not accept the device (functions, queues, extensions).
  static std::expected<std::unique_ptr<VulkanShare>, Refusal> create(pl_vk_inst inst, pl_vulkan vk);
  ~VulkanShare() override;
  VulkanShare(const VulkanShare&) = delete;
  VulkanShare& operator=(const VulkanShare&) = delete;

  // New reference on the shared device for Vulkan; nullptr for any other API.
  AVBufferRef* device(media::HwApi api) const override;
  // The sharing's reference, borrowed: for the export's encoder.
  AVBufferRef* vulkan() const { return device_; }

 private:
  VulkanShare() = default;
  AVBufferRef* device_ = nullptr;
};

}  // namespace kirari::app::play
