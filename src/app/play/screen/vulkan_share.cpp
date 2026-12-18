// Lending the Vulkan device to FFmpeg (interface in vulkan_share.h): the AVVulkanDeviceContext filled with
// libplacebo's instance, device, queues and extensions.
#include "app/play/screen/vulkan_share.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <span>
#include <string>
#include <vector>

extern "C" {
#include <libavutil/buffer.h>
#include <libavutil/error.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_vulkan.h>
}

#include "av/av_error.h"

namespace kirari::app::play {
namespace {

// FFmpeg locks each queue through these functions, like the Vulkan backend: libplacebo holds the lock, and
// user_opaque carries the pl_vulkan.
void lock_queue(AVHWDeviceContext* ctx, std::uint32_t family, std::uint32_t index) {
  const auto vk = static_cast<pl_vulkan>(ctx->user_opaque);
  vk->lock_queue(vk, family, index);
}
void unlock_queue(AVHWDeviceContext* ctx, std::uint32_t family, std::uint32_t index) {
  const auto vk = static_cast<pl_vulkan>(ctx->user_opaque);
  vk->unlock_queue(vk, family, index);
}

}  // namespace

std::expected<std::unique_ptr<VulkanShare>, Refusal> VulkanShare::create(pl_vk_inst inst, pl_vulkan vk) {
  AVBufferRef* ref = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_VULKAN);
  if (ref == nullptr) return refuse(RefusalCode::GpuMemoryExhausted, "av_hwdevice_ctx_alloc");
  std::unique_ptr<VulkanShare> share(new VulkanShare());
  share->device_ = ref;
  auto* ctx = reinterpret_cast<AVHWDeviceContext*>(ref->data);
  auto* hw = static_cast<AVVulkanDeviceContext*>(ctx->hwctx);
  ctx->user_opaque = const_cast<pl_vulkan_t*>(vk);
  hw->get_proc_addr = vk->get_proc_addr;
  hw->inst = vk->instance;
  hw->phys_dev = vk->phys_device;
  hw->act_dev = vk->device;
  // The enabled features, as libplacebo keeps them: the chain lives with it.
  hw->device_features = *vk->features;
  hw->enabled_inst_extensions = inst->extensions;
  hw->nb_enabled_inst_extensions = inst->num_extensions;
  hw->enabled_dev_extensions = vk->extensions;
  hw->nb_enabled_dev_extensions = vk->num_extensions;
  // Deprecated by FFmpeg 7.1 in favour of VK_KHR_internally_synchronized_queues, but still honoured before
  // libavutil 62: without them, FFmpeg would lock its own mutexes, and libplacebo would submit on the same
  // queues alongside.
#if FF_API_VULKAN_SYNC_QUEUES
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
  hw->lock_queue = lock_queue;
  hw->unlock_queue = unlock_queue;
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
#else
#error \
    "libavutil sans lock_queue/unlock_queue : FFmpeg et libplacebo soumettraient sur les mêmes files sans verrou (VK_KHR_internally_synchronized_queues à activer)"
#endif

  // The queue families whose queues libplacebo created, with their capabilities; FFmpeg completes the video
  // operations of those that decode or encode.
  const auto get_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      vk->get_proc_addr(vk->instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  if (get_families == nullptr)
    return refuse(RefusalCode::VendorCallFailed, "vkGetPhysicalDeviceQueueFamilyProperties introuvable");
  std::uint32_t count = 0;
  get_families(vk->phys_device, &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  get_families(vk->phys_device, &count, families.data());
  hw->nb_qf = 0;
  // pl_vulkan.queues is deprecated since libplacebo 6.271, but remains the only list of libplacebo's queues
  // (graphics, compute, transfer). The video families are not in it: they follow.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
  constexpr int kMaxFamilies = static_cast<int>(sizeof(hw->qf) / sizeof(hw->qf[0]));
  for (int i = 0; i < vk->num_queues && hw->nb_qf < kMaxFamilies; ++i) {
    const pl_vulkan_queue& queue = vk->queues[i];
    if (queue.index >= count || queue.count == 0) continue;
    hw->qf[hw->nb_qf++] =
        AVVulkanDeviceQueueFamily{.idx = static_cast<int>(queue.index),
                                  .num = static_cast<int>(queue.count),
                                  .flags = static_cast<VkQueueFlagBits>(families[queue.index].queueFlags),
                                  .video_caps = VK_VIDEO_CODEC_OPERATION_NONE_KHR};
  }
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
  // The video families, created with all their queues (kVideoQueueFlags): without them, FFmpeg finds no
  // decoding queue ("Decoding of hevc is not supported by this device").
  for (std::uint32_t family = 0; family < count && hw->nb_qf < kMaxFamilies; ++family) {
    const VkQueueFamilyProperties& props = families[family];
    if ((props.queueFlags & kVideoQueueFlags) == 0 || props.queueCount == 0) continue;
    const auto listed = std::ranges::any_of(
        std::span(hw->qf, static_cast<std::size_t>(hw->nb_qf)),
        [&](const AVVulkanDeviceQueueFamily& qf) { return qf.idx == static_cast<int>(family); });
    if (listed) continue;
    hw->qf[hw->nb_qf++] = AVVulkanDeviceQueueFamily{.idx = static_cast<int>(family),
                                                    .num = static_cast<int>(props.queueCount),
                                                    .flags = static_cast<VkQueueFlagBits>(props.queueFlags),
                                                    .video_caps = VK_VIDEO_CODEC_OPERATION_NONE_KHR};
  }
  if (hw->nb_qf == 0) return refuse(RefusalCode::VendorCallFailed, "aucune file de libplacebo à partager");
  if (const int err = av_hwdevice_ctx_init(ref); err < 0)
    return refuse(RefusalCode::VendorCallFailed,
                  std::format("av_hwdevice_ctx_init : {}", av::av_error_text(err)));
  return share;
}

VulkanShare::~VulkanShare() {
  av_buffer_unref(&device_);
}

AVBufferRef* VulkanShare::device(media::HwApi api) const {
  if (api != media::HwApi::Vulkan || device_ == nullptr) return nullptr;
  return av_buffer_ref(device_);
}

}  // namespace kirari::app::play
