// The output ring (PlaceboRing) on a real Vulkan device, lavapipe is enough, whose driver can be told to have
// no memory left. Skipped without a Vulkan device.
#include <string_view>

#include <catch2/catch_test_macros.hpp>
#include <libplacebo/log.h>
#include <libplacebo/vulkan.h>

#include "../../support/vulkan_loader.h"
#include "app/play/live/stage_fallback.h"
#include "app/play/screen/placebo_impl.h"
#include "core/ring.h"

namespace kirari::app::play {
namespace {

// The loader's functions, except vkAllocateMemory, which refuses while `full` is set.
struct FullCard {
  static inline PFN_vkGetInstanceProcAddr instance_proc = nullptr;
  static inline PFN_vkGetDeviceProcAddr device_proc = nullptr;
  static inline PFN_vkAllocateMemory allocate = nullptr;
  static inline bool full = false;

  static VKAPI_ATTR VkResult VKAPI_CALL allocate_memory(VkDevice device, const VkMemoryAllocateInfo* info,
                                                        const VkAllocationCallbacks* callbacks,
                                                        VkDeviceMemory* memory) {
    return full ? VK_ERROR_OUT_OF_DEVICE_MEMORY : allocate(device, info, callbacks, memory);
  }
  static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL from_device(VkDevice device, const char* name) {
    const PFN_vkVoidFunction found = device_proc(device, name);
    if (found == nullptr || std::string_view(name) != "vkAllocateMemory") return found;
    allocate = reinterpret_cast<PFN_vkAllocateMemory>(found);
    return reinterpret_cast<PFN_vkVoidFunction>(&allocate_memory);
  }
  static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL from_instance(VkInstance instance, const char* name) {
    const PFN_vkVoidFunction found = instance_proc(instance, name);
    if (found == nullptr || std::string_view(name) != "vkGetDeviceProcAddr") return found;
    device_proc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(found);
    return reinterpret_cast<PFN_vkVoidFunction>(&from_device);
  }
};

struct Device {
  pl_log log = pl_log_create(PL_API_VER, nullptr);
  pl_vk_inst inst = nullptr;
  pl_vulkan vk = nullptr;
  Device() {
    pl_vk_inst_params inst_params{};
    inst_params.get_proc_addr = kirari::test::vulkan_loader();
    inst = pl_vk_inst_create(log, &inst_params);
    if (inst == nullptr) return;
    FullCard::full = false;
    FullCard::instance_proc = inst->get_proc_addr;
    pl_vulkan_params params = pl_vulkan_default_params;
    params.instance = inst->instance;
    params.get_proc_addr = &FullCard::from_instance;
    params.allow_software = true;
    vk = pl_vulkan_create(log, &params);
  }
  ~Device() {
    pl_vulkan_destroy(&vk);
    pl_vk_inst_destroy(&inst);
    pl_log_destroy(&log);
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

}  // namespace

TEST_CASE("ring: images the card has no memory for are refused as such, for their video only",
          "[app][ring]") {
  const Device device;
  if (device.vk == nullptr) SKIP("no Vulkan device");
  REQUIRE(FullCard::allocate != nullptr);
  PlaceboRing ring;
  FullCard::full = true;
  const auto refused = ring.create(device.vk->gpu, 1920, 1080, 3, false);
  FullCard::full = false;
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::GpuMemoryExhausted);
  CHECK(StageMemory::passing(refused.error()));
  // The memory comes back: the same ring opens.
  const auto slots = ring.create(device.vk->gpu, 64, 64, 2, false);
  CHECK(slots);
  ring.clear(device.vk->gpu);
}

}  // namespace kirari::app::play
