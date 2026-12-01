#include <array>
#include <ncnn/option.h>

// Préfixe de la sonde d'adoption, généré par build_private.py pour partager le faux pilote.
#include "borrowed_fake.inc"

namespace {

struct TimelineInfo {
  VkStructureType type;
  const void* next;
  std::uint32_t waits;
  const std::uint64_t* wait_values;
  std::uint32_t signals;
  const std::uint64_t* signal_values;
};

struct AsyncTrace {
  ncnn::VkComputeTimelinePoint wait{};
  ncnn::VkComputeTimelinePoint signal{};
  VkFence pending{};
  VkResult submit_result = VK_SUCCESS;
  VkResult wait_result = VK_SUCCESS;
  int submits = 0;
  int checks = 0;
  int retires = 0;
  int resets = 0;
  bool fail_begin = false;
} async_trace;

VkResult VKAPI_CALL submit_async(VkQueue handle, std::uint32_t count, const VkSubmitInfo* submit_info,
                                 VkFence fence) {
  if (!submit_info->pNext) return submit(handle, count, submit_info, fence);
  assert(handle == queue && count == 1 && trace.in_lock && fence && !async_trace.pending);
  assert(submit_info->commandBufferCount == 1 && submit_info->pCommandBuffers[0]);
  assert(submit_info->signalSemaphoreCount == 1 &&
         submit_info->pSignalSemaphores[0] == async_trace.signal.semaphore);
  const auto& timeline = *static_cast<const TimelineInfo*>(submit_info->pNext);
  assert(static_cast<std::uint32_t>(timeline.type) == 1000207003 && !timeline.next);
  assert(timeline.signals == 1 && timeline.signal_values[0] == async_trace.signal.value);
  if (async_trace.wait.semaphore) {
    assert(submit_info->waitSemaphoreCount == 1 &&
           submit_info->pWaitSemaphores[0] == async_trace.wait.semaphore);
    assert(submit_info->pWaitDstStageMask[0] == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    assert(timeline.waits == 1 && timeline.wait_values[0] == async_trace.wait.value);
  } else {
    assert(!submit_info->waitSemaphoreCount && !submit_info->pWaitSemaphores &&
           !submit_info->pWaitDstStageMask);
    assert(!timeline.waits && !timeline.wait_values);
  }
  ++async_trace.submits;
  ++trace.submit;
  if (async_trace.submit_result == VK_SUCCESS) async_trace.pending = fence;
  return async_trace.submit_result;
}

VkResult VKAPI_CALL wait_async(VkDevice handle, std::uint32_t count, const VkFence* fences, VkBool32 all,
                               std::uint64_t timeout) {
  assert(handle == device && count == 1 && !trace.in_lock && all == VK_TRUE);
  if (fences[0] != async_trace.pending) return wait_fences(handle, count, fences, all, timeout);
  ++async_trace.checks;
  if (!timeout) return VK_TIMEOUT;
  if (async_trace.wait_result == VK_SUCCESS || async_trace.wait_result == VK_ERROR_DEVICE_LOST) {
    async_trace.pending = VK_NULL_HANDLE;
    ++async_trace.retires;
  }
  return async_trace.wait_result;
}

VkResult VKAPI_CALL reset_fences(VkDevice handle, std::uint32_t count, const VkFence* fences) {
  assert(handle == device && count == 1 && fences[0] != async_trace.pending);
  ++async_trace.resets;
  return VK_SUCCESS;
}

void VKAPI_CALL destroy_fence(VkDevice handle, VkFence fence, const VkAllocationCallbacks* allocator) {
  assert(fence != async_trace.pending);
  release_object(handle, fence, allocator);
}

VkResult VKAPI_CALL begin_async(VkCommandBuffer buffer, const VkCommandBufferBeginInfo* begin) {
  return async_trace.fail_begin ? VK_ERROR_OUT_OF_HOST_MEMORY : begin_commands(buffer, begin);
}

PFN_vkVoidFunction VKAPI_CALL instance_proc_async(VkInstance handle, const char* name) {
  if (std::strcmp(name, "vkQueueSubmit") == 0) return reinterpret_cast<PFN_vkVoidFunction>(submit_async);
  if (std::strcmp(name, "vkWaitForFences") == 0) return reinterpret_cast<PFN_vkVoidFunction>(wait_async);
  if (std::strcmp(name, "vkResetFences") == 0) return reinterpret_cast<PFN_vkVoidFunction>(reset_fences);
  if (std::strcmp(name, "vkDestroyFence") == 0) return reinterpret_cast<PFN_vkVoidFunction>(destroy_fence);
  if (std::strcmp(name, "vkBeginCommandBuffer") == 0)
    return reinterpret_cast<PFN_vkVoidFunction>(begin_async);
  return instance_proc(handle, name);
}

class ExternalBufferAllocator : public ncnn::VkAllocator {
 public:
  explicit ExternalBufferAllocator(const ncnn::VulkanDevice* runtime) : ncnn::VkAllocator(runtime) {
    mappable = true;
    coherent = true;
  }

  ncnn::VkBufferMemory* fastMalloc(std::size_t) override { return nullptr; }
  ncnn::VkImageMemory* fastMalloc(int, int, int, std::size_t, int) override { return nullptr; }
  void fastFree(ncnn::VkBufferMemory*) override { assert(false); }
  void fastFree(ncnn::VkImageMemory*) override { assert(false); }
};

void check_readback(const ncnn::VulkanDevice* runtime) {
  std::array<float, 4> expected{1.0F, 2.0F, 3.0F, 4.0F};
  ExternalBufferAllocator allocator(runtime);
  ncnn::VkBufferMemory buffer{};
  buffer.buffer = fake_handle<VkBuffer>(0x800);
  buffer.capacity = sizeof(expected);
  buffer.mapped_ptr = expected.data();
  buffer.access_flags = VK_ACCESS_SHADER_WRITE_BIT;
  buffer.stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  ncnn::VkMat src(4, &buffer, sizeof(float), &allocator);
  ncnn::Mat downloaded;

  ncnn::VkCompute commands(runtime);
  commands.record_clone(src, downloaded, ncnn::Option{});
  const int submitted = trace.submit;
  assert(commands.submit_async(nullptr, async_trace.signal) == VK_ERROR_FEATURE_NOT_PRESENT);
  assert(trace.submit == submitted && !downloaded.empty());
  assert(commands.submit_and_wait() == 0);
  assert(std::memcmp(downloaded.data, expected.data(), sizeof(expected)) == 0);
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
  vk.get_instance_proc_addr = reinterpret_cast<kirari::VoidFunction>(instance_proc_async);
  vk.families.push_back({family, 2, kirari::queue_flags::kCompute, 0});
  vk.compute = {family, kQueueIndex};
  vk.lock_queue = lock_queue;
  vk.unlock_queue = unlock_queue;
  vk.queue_context = &trace;

  const auto adopted = adopt_context(render, {}, QueueUse::Shared);
  assert(adopted && (*adopted)->is_borrowed());
  const auto* runtime = *adopted;
  assert(runtime->info.rough_score() >= 50 && runtime->info.rough_score() < 60);
  const auto timeline = fake_handle<VkSemaphore>(0x700);
  async_trace.wait = {timeline, 4};
  async_trace.signal = {timeline, 5};
  {
    ncnn::VkCompute commands(runtime);
    assert(commands.wait_async(0) == VK_NOT_READY);
    const ncnn::VkComputeTimelinePoint zero{VK_NULL_HANDLE, 0};
    assert(commands.submit_async(nullptr, zero) == VK_ERROR_INITIALIZATION_FAILED);
    assert(commands.submit_async(&async_trace.signal, async_trace.signal) == VK_ERROR_INITIALIZATION_FAILED);
    assert(commands.submit_async(&async_trace.wait, async_trace.signal) == VK_SUCCESS);
    assert(async_trace.checks == 0 && !trace.in_lock);
    assert(commands.submit_and_wait() == -1 && commands.reset() == -1);
    assert(commands.submit_async(&async_trace.wait, async_trace.signal) == VK_ERROR_INITIALIZATION_FAILED);
    assert(commands.wait_async(0) == VK_TIMEOUT && commands.reset() == -1);
    // Le premier fence est encore en vol, mais la file et le verrou sont réutilisables.
    ncnn::VkCompute second(runtime);
    assert(second.submit_and_wait() == 0);
    assert(commands.wait_async(1234) == VK_SUCCESS && commands.wait_async(0) == VK_SUCCESS);
    assert(commands.reset() == 0 && commands.submit_and_wait() == 0);
  }
  async_trace.wait = {};
  async_trace.signal = {timeline, 6};
  {
    ncnn::VkCompute commands(runtime);
    assert(commands.submit_async(nullptr, async_trace.signal) == VK_SUCCESS);
    // Destruction sans appel explicite à wait_async.
  }
  assert(!async_trace.pending && async_trace.retires == 2);
  check_readback(runtime);
  {
    ncnn::VkCompute commands(runtime);
    async_trace.fail_begin = true;
    const int submitted = trace.submit;
    assert(commands.submit_async(nullptr, async_trace.signal) == VK_ERROR_INITIALIZATION_FAILED);
    assert(trace.submit == submitted && commands.wait_async(0) == VK_NOT_READY);
    assert(commands.reset() == 0);
    async_trace.fail_begin = false;
  }
  {
    ncnn::VkCompute commands(runtime);
    async_trace.submit_result = VK_ERROR_OUT_OF_HOST_MEMORY;
    assert(commands.submit_async(nullptr, async_trace.signal) == VK_ERROR_OUT_OF_HOST_MEMORY);
    assert(commands.wait_async(0) == VK_NOT_READY && commands.reset() == 0 && !trace.in_lock);
    async_trace.submit_result = VK_SUCCESS;
  }
  {
    ncnn::VkCompute commands(runtime);
    assert(commands.submit_async(nullptr, async_trace.signal) == VK_SUCCESS);
    async_trace.wait_result = VK_ERROR_DEVICE_LOST;
    assert(commands.wait_async(1234) == VK_ERROR_DEVICE_LOST);
    assert(commands.wait_async(0) == VK_ERROR_DEVICE_LOST && commands.reset() == -1);
  }
  ncnn::destroy_gpu_instance();
  assert(!async_trace.pending && async_trace.retires == 3 && async_trace.resets == 3);
  assert(!trace.in_lock && trace.locked == trace.submit && trace.unlocked == trace.submit);
  assert(!trace.live_objects && !trace.device_waits && !trace.destroyed_devices &&
         !trace.destroyed_instances);
  std::printf("CPU_ONLY async_submits=%d fence_checks=%d retired=%d resets=%d queue_locks=%d readback=1\n",
              async_trace.submits, async_trace.checks, async_trace.retires, async_trace.resets, trace.locked);
}
