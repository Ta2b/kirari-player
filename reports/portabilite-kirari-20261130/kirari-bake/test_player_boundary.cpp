#include <cassert>

#include "player_boundary.h"

namespace {

void resolve() {}
void lock(void*, std::uint32_t, std::uint32_t) {}

class FixtureAllocator final : public ncnn::VkAllocator {
 public:
  explicit FixtureAllocator(const ncnn::VulkanDevice* device) : VkAllocator(device) {
    allocation.buffer = reinterpret_cast<VkBuffer>(0x1000U);
    allocation.offset = 256;
    allocation.capacity = 1024;
  }

  ncnn::VkBufferMemory* fastMalloc(std::size_t bytes) override {
    assert(bytes <= allocation.capacity);
    return &allocation;
  }
  void fastFree(ncnn::VkBufferMemory* ptr) override { assert(ptr == &allocation); }
  ncnn::VkImageMemory* fastMalloc(int, int, int, std::size_t, int) override { return nullptr; }
  void fastFree(ncnn::VkImageMemory*) override { assert(false); }

  ncnn::VkBufferMemory allocation{};
};

}  // namespace

int main() {
  using namespace kirari;
  using namespace kirari::ncnn_portable;

  assert(supports_precision(Precision::Float32, false, false));
  assert(!supports_precision(Precision::HalfStorage, false, false));
  assert(!supports_precision(Precision::HalfArithmetic, false, true));
  assert(supports_precision(Precision::HalfStorage, true, false));
  assert(supports_precision(Precision::HalfArithmetic, true, true));
  assert(!supports_precision(Precision::HalfArithmetic, true, false));

  GpuDevice render;
  assert(!validate_context(render, nullptr).empty());
  auto& vk = render.vulkan.emplace();
  int instance{}, physical{}, device{}, other{};
  vk.instance = &instance;
  vk.physical_device = &physical;
  vk.device = &device;
  vk.get_instance_proc_addr = resolve;
  vk.families.push_back({2, 1, queue_flags::kCompute, 0});
  vk.compute = {2, 0};
  const auto shared = reinterpret_cast<VkDevice>(&device);
  assert(validate_context(render, shared).empty());
  assert(!validate_context(render, reinterpret_cast<VkDevice>(&other)).empty());
  vk.compute.index = 1;
  assert(!validate_context(render, shared).empty());
  vk.compute.index = 0;
  vk.lock_queue = lock;
  assert(!validate_context(render, shared).empty());
  vk.unlock_queue = lock;
  assert(validate_context(render, shared).empty());

  // Les objets Vulkan factices ne sont jamais ouverts ni déréférencés.
  const auto* ncnn_device = reinterpret_cast<const ncnn::VulkanDevice*>(&device);
  FixtureAllocator allocator(ncnn_device);
  const ncnn::VkMat tensor(5, 3, 2, 8U, 4, &allocator);
  const auto view = tensor_view(tensor, ncnn_device, 2, 256, 1024);
  assert(view && view->width == 5 && view->height == 3 && view->channels == 8);
  assert(view->pack == 4 && view->cstep == 16 && view->bytes == 256 && view->offset == 256);
  assert(!tensor_view(tensor, ncnn_device, 4, 256, 1024));
  assert(!tensor_view(tensor, ncnn_device, 2, 512, 1024));
  assert(!tensor_view(tensor, ncnn_device, 2, 256, 255));
  assert(!tensor_view(tensor, reinterpret_cast<const ncnn::VulkanDevice*>(&other), 2, 256, 1024));
  allocator.allocation.capacity = 255;
  assert(!tensor_view(tensor, ncnn_device, 2, 256, 1024));
  allocator.allocation.capacity = 1024;
  const ncnn::VkMat external(5, 3, 2, &allocator.allocation, 8U, 4, &allocator);
  assert(!tensor_view(external, ncnn_device, 2, 256, 1024));
}
