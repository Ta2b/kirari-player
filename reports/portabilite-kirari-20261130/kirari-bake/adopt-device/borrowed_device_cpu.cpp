#include <cassert>
#include <cstdio>
#include <cstring>
#include <ncnn/command.h>
#include <type_traits>

#include "kirari_adopt.h"

namespace {

template <typename Handle>
Handle fake_handle(std::uintptr_t value) {
  if constexpr (std::is_pointer_v<Handle>) {
    return reinterpret_cast<Handle>(value);
  } else {
    return static_cast<Handle>(value);
  }
}

const auto instance = fake_handle<VkInstance>(0x100);
const auto physical = fake_handle<VkPhysicalDevice>(0x200);
const auto device = fake_handle<VkDevice>(0x300);
const auto queue = fake_handle<VkQueue>(0x400);
constexpr std::uint32_t family = 2;
constexpr std::uint32_t kQueueIndex = 1;

struct Trace {
  int submit = 0;
  int fenced = 0;
  int locked = 0;
  int unlocked = 0;
  int destroyed_devices = 0;
  int destroyed_instances = 0;
  int device_waits = 0;
  int live_objects = 0;
  bool in_lock = false;
  bool fail_submit = false;
  bool driver_fp16 = true;
} trace;

void lock_queue(void* data, std::uint32_t queue_family, std::uint32_t queue_index) {
  assert(data == &trace && !trace.in_lock && queue_family == family && queue_index == kQueueIndex);
  trace.in_lock = true;
  ++trace.locked;
}

void unlock_queue(void* data, std::uint32_t queue_family, std::uint32_t queue_index) {
  assert(data == &trace && trace.in_lock && queue_family == family && queue_index == kQueueIndex);
  trace.in_lock = false;
  ++trace.unlocked;
}

VkResult VKAPI_CALL enumerate(VkInstance handle, std::uint32_t* count, VkPhysicalDevice* out) {
  assert(handle == instance);
  if (out) {
    assert(*count == 1);
    *out = physical;
  }
  *count = 1;
  return VK_SUCCESS;
}

void VKAPI_CALL queue_families(VkPhysicalDevice handle, std::uint32_t* count, VkQueueFamilyProperties* out) {
  assert(handle == physical);
  if (out) {
    assert(*count == 3);
    out[family].queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    out[family].queueCount = 2;
  }
  *count = 3;
}

void VKAPI_CALL device_queue(VkDevice handle, std::uint32_t queue_family, std::uint32_t queue_index,
                             VkQueue* out) {
  assert(handle == device);
  *out = queue_family == family && queue_index == kQueueIndex ? queue : VK_NULL_HANDLE;
}

void VKAPI_CALL properties(VkPhysicalDevice handle, VkPhysicalDeviceProperties* out) {
  assert(handle == physical);
  *out = {};
  out->apiVersion = VK_MAKE_VERSION(1, 2, 0);
  out->deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
  out->limits.maxComputeWorkGroupInvocations = 256;
  out->limits.minStorageBufferOffsetAlignment = 16;
  out->limits.bufferImageGranularity = 16;
}

void VKAPI_CALL properties2(VkPhysicalDevice handle, VkPhysicalDeviceProperties2KHR* out) {
  properties(handle, &out->properties);
  // Le pilote annonce des subgroups, que le profil réduit NCNN doit masquer.
  if (out->pNext) {
    auto* subgroup = static_cast<VkPhysicalDeviceSubgroupProperties*>(out->pNext);
    assert(subgroup->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES);
    subgroup->subgroupSize = 32;
    subgroup->supportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT;
  }
}

void VKAPI_CALL features2(VkPhysicalDevice handle, VkPhysicalDeviceFeatures2KHR* out) {
  assert(handle == physical);
  auto* storage = static_cast<VkPhysicalDevice16BitStorageFeaturesKHR*>(out->pNext);
  auto* arithmetic = static_cast<VkPhysicalDeviceFloat16Int8FeaturesKHR*>(storage->pNext);
  storage->storageBuffer16BitAccess = trace.driver_fp16;
  storage->uniformAndStorageBuffer16BitAccess = trace.driver_fp16;
  arithmetic->shaderFloat16 = trace.driver_fp16;
}

void VKAPI_CALL memory_properties(VkPhysicalDevice handle, VkPhysicalDeviceMemoryProperties* out) {
  assert(handle == physical);
  *out = {};
  out->memoryHeapCount = 1;
  out->memoryHeaps[0].size = 1 << 20;
  out->memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
  out->memoryTypeCount = 1;
  out->memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
}

VkResult VKAPI_CALL image_properties(VkPhysicalDevice, VkFormat, VkImageType, VkImageTiling,
                                     VkImageUsageFlags, VkImageCreateFlags, VkImageFormatProperties*) {
  return VK_ERROR_FORMAT_NOT_SUPPORTED;
}

template <typename Info, typename Handle>
VkResult VKAPI_CALL make_object(VkDevice handle, const Info*, const VkAllocationCallbacks*, Handle* out) {
  assert(handle == device);
  *out = fake_handle<Handle>(0x500 + ++trace.live_objects);
  return VK_SUCCESS;
}

template <typename Handle>
void VKAPI_CALL release_object(VkDevice handle, Handle object, const VkAllocationCallbacks*) {
  assert(handle == device && object && trace.live_objects > 0);
  --trace.live_objects;
}

void VKAPI_CALL buffer_requirements(VkDevice handle, VkBuffer, VkMemoryRequirements* out) {
  assert(handle == device);
  *out = {16384, 16, 1};
}

VkResult VKAPI_CALL bind_buffer(VkDevice handle, VkBuffer, VkDeviceMemory, VkDeviceSize) {
  assert(handle == device);
  return VK_SUCCESS;
}

VkResult VKAPI_CALL make_commands(VkDevice handle, const VkCommandBufferAllocateInfo* info,
                                  VkCommandBuffer* out) {
  assert(handle == device && info->commandBufferCount == 1);
  *out = fake_handle<VkCommandBuffer>(0x600 + ++trace.live_objects);
  return VK_SUCCESS;
}

void VKAPI_CALL release_commands(VkDevice handle, VkCommandPool, std::uint32_t count,
                                 const VkCommandBuffer*) {
  assert(handle == device && count == 1 && trace.live_objects > 0);
  --trace.live_objects;
}

VkResult VKAPI_CALL begin_commands(VkCommandBuffer, const VkCommandBufferBeginInfo*) {
  return VK_SUCCESS;
}
VkResult VKAPI_CALL end_commands(VkCommandBuffer) {
  return VK_SUCCESS;
}
VkResult VKAPI_CALL reset_commands(VkCommandBuffer, VkCommandBufferResetFlags) {
  return VK_SUCCESS;
}

void VKAPI_CALL barrier(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags,
                        std::uint32_t, const VkMemoryBarrier*, std::uint32_t, const VkBufferMemoryBarrier*,
                        std::uint32_t, const VkImageMemoryBarrier*) {}

VkResult VKAPI_CALL submit(VkQueue handle, std::uint32_t count, const VkSubmitInfo*, VkFence) {
  assert(handle == queue && count == 1 && trace.in_lock);
  ++trace.submit;
  return trace.fail_submit ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
}

VkResult VKAPI_CALL wait_fences(VkDevice handle, std::uint32_t count, const VkFence*, VkBool32,
                                std::uint64_t) {
  assert(handle == device && count == 1 && !trace.in_lock);
  ++trace.fenced;
  return VK_SUCCESS;
}

void VKAPI_CALL destroy_device(VkDevice, const VkAllocationCallbacks*) {
  ++trace.destroyed_devices;
}
void VKAPI_CALL destroy_instance(VkInstance, const VkAllocationCallbacks*) {
  ++trace.destroyed_instances;
}
VkResult VKAPI_CALL device_wait(VkDevice) {
  ++trace.device_waits;
  return VK_SUCCESS;
}

PFN_vkVoidFunction VKAPI_CALL device_proc(VkDevice handle, const char* name) {
  assert(handle == device);
  return std::strcmp(name, "vkGetDeviceQueue") == 0 ? reinterpret_cast<PFN_vkVoidFunction>(device_queue)
                                                    : nullptr;
}

PFN_vkVoidFunction VKAPI_CALL instance_proc(VkInstance handle, const char* name) {
  assert(handle == instance);
#define MOCK_VK(symbol, ...) \
  if (std::strcmp(name, "vk" #symbol) == 0) return reinterpret_cast<PFN_vkVoidFunction>(__VA_ARGS__)
  MOCK_VK(EnumeratePhysicalDevices, enumerate);
  MOCK_VK(GetPhysicalDeviceQueueFamilyProperties, queue_families);
  MOCK_VK(GetPhysicalDeviceProperties, properties);
  MOCK_VK(GetPhysicalDeviceProperties2, properties2);
  MOCK_VK(GetPhysicalDeviceFeatures2, features2);
  MOCK_VK(GetPhysicalDeviceMemoryProperties, memory_properties);
  MOCK_VK(GetPhysicalDeviceImageFormatProperties, image_properties);
  MOCK_VK(GetDeviceProcAddr, device_proc);
  MOCK_VK(QueueSubmit, submit);
  MOCK_VK(WaitForFences, wait_fences);
  MOCK_VK(CreateBuffer, make_object<VkBufferCreateInfo, VkBuffer>);
  MOCK_VK(AllocateMemory, make_object<VkMemoryAllocateInfo, VkDeviceMemory>);
  MOCK_VK(CreateCommandPool, make_object<VkCommandPoolCreateInfo, VkCommandPool>);
  MOCK_VK(CreateFence, make_object<VkFenceCreateInfo, VkFence>);
  MOCK_VK(CreatePipelineCache, make_object<VkPipelineCacheCreateInfo, VkPipelineCache>);
  MOCK_VK(DestroyBuffer, release_object<VkBuffer>);
  MOCK_VK(FreeMemory, release_object<VkDeviceMemory>);
  MOCK_VK(DestroyCommandPool, release_object<VkCommandPool>);
  MOCK_VK(DestroyFence, release_object<VkFence>);
  MOCK_VK(DestroyPipelineCache, release_object<VkPipelineCache>);
  MOCK_VK(GetBufferMemoryRequirements, buffer_requirements);
  MOCK_VK(BindBufferMemory, bind_buffer);
  MOCK_VK(AllocateCommandBuffers, make_commands);
  MOCK_VK(FreeCommandBuffers, release_commands);
  MOCK_VK(BeginCommandBuffer, begin_commands);
  MOCK_VK(EndCommandBuffer, end_commands);
  MOCK_VK(ResetCommandBuffer, reset_commands);
  MOCK_VK(CmdPipelineBarrier, barrier);
  MOCK_VK(DestroyDevice, destroy_device);
  MOCK_VK(DestroyInstance, destroy_instance);
  MOCK_VK(DeviceWaitIdle, device_wait);
#undef MOCK_VK
  return nullptr;
}

}  // namespace

int main() {
  using namespace kirari::ncnn_portable;
  kirari::GpuDevice render;
  auto& vk = render.vulkan.emplace();
  vk.instance = instance;
  vk.physical_device = physical;
  vk.device = device;
  vk.api_version = VK_MAKE_VERSION(1, 2, 0);
  vk.get_instance_proc_addr = reinterpret_cast<kirari::VoidFunction>(instance_proc);
  vk.families.push_back({family, 2, kirari::queue_flags::kCompute, 0});
  vk.compute = {family, kQueueIndex};

  assert(!adopt_context(render, {}, QueueUse::Shared));
  vk.lock_queue = lock_queue;
  assert(!adopt_context(render, {}, QueueUse::Shared));
  vk.unlock_queue = unlock_queue;
  vk.queue_context = &trace;

  trace.driver_fp16 = false;
  assert(!adopt_context(render, {true, false, false}, QueueUse::Shared));
  assert(ncnn::get_gpu_instance() == VK_NULL_HANDLE);
  trace.driver_fp16 = true;

  for (const bool fp16 : {false, true}) {
    const auto runtime = adopt_context(render, {fp16, false, fp16}, QueueUse::Shared);
    assert(runtime && (*runtime)->vkdevice() == device && ncnn::get_gpu_instance() == instance);
    assert(ncnn::get_gpu_count() == 1 && ncnn::get_default_gpu_index() == 0);
    assert(!adopt_context(render, {}, QueueUse::Shared));
    const auto& info = (*runtime)->info;
    assert(info.compute_queue_family_index() == family && info.compute_queue_count() == 1);
    assert(info.unified_compute_transfer_queue() && info.transfer_queue_family_index() == family);
    assert(info.support_fp16_storage() == fp16 && info.support_fp16_arithmetic() == fp16);
    assert(!info.support_fp16_uniform() && !info.support_image_storage() && !info.support_subgroup_ops() &&
           !info.support_VK_KHR_push_descriptor());

    {
      ncnn::VkCompute compute(*runtime);
      assert(compute.submit_and_wait() == 0);
      ncnn::VkTransfer transfer(*runtime);
      assert(transfer.submit_and_wait() == 0);

      trace.fail_submit = true;
      ncnn::VkCompute rejected_submission(*runtime);
      assert(rejected_submission.submit_and_wait() == -1);
      assert(!trace.in_lock);
      trace.fail_submit = false;
    }

    ncnn::destroy_gpu_instance();
    assert(ncnn::get_gpu_instance() == VK_NULL_HANDLE);
    assert(trace.live_objects == 0 && trace.destroyed_devices == 0 && trace.destroyed_instances == 0 &&
           trace.device_waits == 0);
  }
  assert(trace.submit == 8 && trace.locked == 8 && trace.unlocked == 8 && trace.fenced == 6);
  std::printf(
      "CPU_ONLY submits=%d locks=%d unlocks=%d fence_waits=%d "
      "live_resources=%d destroy_device=%d destroy_instance=%d device_wait=%d\n",
      trace.submit, trace.locked, trace.unlocked, trace.fenced, trace.live_objects, trace.destroyed_devices,
      trace.destroyed_instances, trace.device_waits);

  trace.fail_submit = true;
  assert(!adopt_context(render, {}, QueueUse::Shared));
  trace.fail_submit = false;
  assert(ncnn::get_gpu_instance() == VK_NULL_HANDLE);
  assert(trace.submit == 9 && trace.locked == 9 && trace.unlocked == 9 && trace.fenced == 6);
  assert(trace.live_objects == 0 && trace.destroyed_devices == 0 && trace.destroyed_instances == 0 &&
         trace.device_waits == 0);
  std::puts("CPU_ONLY failed_initialization_released_runtime_objects preserved_owner_handles");
}
