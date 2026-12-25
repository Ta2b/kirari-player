// Bounded sub-allocator, buffers, host upload and read-back, RGBA16 image.
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/compute/destroyed_log.h"
#include "rig.h"
#include "storage_image.h"

using namespace kirari;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;

namespace {

constexpr VkDeviceSize kKiB = 1024;
constexpr VkDeviceSize kMiB = 1024 * kKiB;

std::vector<std::byte> pattern(std::size_t count, unsigned seed) {
  std::vector<std::byte> bytes(count);
  for (std::size_t i = 0; i < count; ++i) bytes[i] = static_cast<std::byte>((i * 37U + seed) & 0xFFU);
  return bytes;
}

}  // namespace

TEST_CASE("memory: portions of the same block, stitched back on release", "[vk_compute][memory]") {
  Rig rig = make_rig();
  auto memory =
      require_value(MemoryAllocator::create(*rig.context, {.block_size = kMiB, .budget = 4 * kMiB}));
  // The block filled: sixteen portions of 64 KiB, no free tail to fit the next one.
  std::vector<std::optional<Buffer>> buffers;
  for (int i = 0; i < 16; ++i) {
    buffers.emplace_back(require_value(Buffer::create(*rig.context, *memory, 64 * kKiB, MemoryUse::Device)));
  }
  REQUIRE(memory->block_count() == 1);
  CHECK(memory->reserved() == kMiB);
  CHECK(memory->used() == kMiB);
  // Two freed neighbours, stitched back, leave a 128 KiB place in the same block: the second one given back
  // joins the next.
  buffers[2].reset();
  buffers[1].reset();
  buffers.emplace_back(require_value(Buffer::create(*rig.context, *memory, 128 * kKiB, MemoryUse::Device)));
  CHECK(memory->block_count() == 1);
  // Three neighbours, the middle one given back last: stitched on both sides, 192 KiB.
  buffers[5].reset();
  buffers[7].reset();
  buffers[6].reset();
  buffers.emplace_back(require_value(Buffer::create(*rig.context, *memory, 192 * kKiB, MemoryUse::Device)));
  CHECK(memory->block_count() == 1);
  buffers.clear();
  // The empty block stays in reserve; the next request takes it back.
  CHECK(memory->block_count() == 1);
  CHECK(memory->spare_count() == 1);
  CHECK(memory->reserved() == kMiB);
  CHECK(memory->used() == 0);
  buffers.emplace_back(require_value(Buffer::create(*rig.context, *memory, 64 * kKiB, MemoryUse::Device)));
  CHECK(memory->block_count() == 1);
  CHECK(memory->spare_count() == 0);
}

TEST_CASE("memory: a single spare block per type, taken back by the budget", "[vk_compute][memory]") {
  Rig rig = make_rig();
  auto memory =
      require_value(MemoryAllocator::create(*rig.context, {.block_size = kMiB, .budget = 2 * kMiB}));
  {
    Buffer a = require_value(Buffer::create(*rig.context, *memory, 768 * kKiB, MemoryUse::Device));
    Buffer b = require_value(Buffer::create(*rig.context, *memory, 768 * kKiB, MemoryUse::Device));
    CHECK(memory->block_count() == 2);
  }
  // Two empty blocks of the same type: only one stays.
  CHECK(memory->block_count() == 1);
  CHECK(memory->spare_count() == 1);
  CHECK(memory->reserved() == kMiB);
  // A separate block (larger than a block) does not fit with the reserve: it is given back first.
  Buffer big = require_value(Buffer::create(*rig.context, *memory, 3 * kMiB / 2, MemoryUse::Device));
  CHECK(memory->block_count() == 1);
  CHECK(memory->spare_count() == 0);
  CHECK(memory->reserved() == 3 * kMiB / 2);
}

TEST_CASE("memory: a block of its own size does not go into the spares", "[vk_compute][memory]") {
  Rig rig = make_rig();
  auto memory =
      require_value(MemoryAllocator::create(*rig.context, {.block_size = kMiB, .budget = 4 * kMiB}));
  {
    Buffer big = require_value(Buffer::create(*rig.context, *memory, 2 * kMiB, MemoryUse::Device));
  }
  CHECK(memory->block_count() == 0);
  CHECK(memory->reserved() == 0);
}

TEST_CASE("memory: images take a block of their exact size", "[vk_compute][memory]") {
  Rig rig = make_rig();
  auto memory = require_value(
      MemoryAllocator::create(*rig.context, {.block_size = kMiB, .budget = 4 * kMiB, .large_spares = kMiB}));
  const VkMemoryRequirements images{.size = 128 * kKiB, .alignment = kKiB, .memoryTypeBits = ~0U};
  {
    const Allocation first = require_value(memory->allocate(images, MemoryUse::Device, Tiling::Optimal));
    CHECK(memory->reserved() == 128 * kKiB);
    // Buffers keep their blocks.
    const Buffer buffer = require_value(Buffer::create(*rig.context, *memory, kKiB, MemoryUse::Device));
    CHECK(memory->reserved() == kMiB + 128 * kKiB);
  }
  // Kept empty for the next engine of this size.
  const Allocation again = require_value(memory->allocate(images, MemoryUse::Device, Tiling::Optimal));
  CHECK(memory->block_count() == 2);
  CHECK(memory->reserved() == kMiB + 128 * kKiB);
}

TEST_CASE("memory: own blocks kept spare up to large_spares", "[vk_compute][memory]") {
  Rig rig = make_rig();
  auto memory = require_value(MemoryAllocator::create(
      *rig.context, {.block_size = kMiB, .budget = 8 * kMiB, .large_spares = 5 * kMiB}));
  {
    Buffer big = require_value(Buffer::create(*rig.context, *memory, 2 * kMiB, MemoryUse::Device));
  }
  // Kept empty, then taken back as is by the same size: no new block.
  CHECK(memory->block_count() == 1);
  CHECK(memory->spare_count() == 1);
  {
    Buffer again = require_value(Buffer::create(*rig.context, *memory, 2 * kMiB, MemoryUse::Device));
    CHECK(memory->block_count() == 1);
    CHECK(memory->reserved() == 2 * kMiB);
    // Two more own blocks: 2 + 3 + 4 MiB empty exceed 5 MiB, the oldest go.
    Buffer three = require_value(Buffer::create(*rig.context, *memory, 3 * kMiB, MemoryUse::Device));
  }
  CHECK(memory->reserved() == 5 * kMiB);
  {
    Buffer four = require_value(Buffer::create(*rig.context, *memory, 4 * kMiB, MemoryUse::Device));
  }
  CHECK(memory->reserved() == 4 * kMiB);
  {
    // The budget takes back the reserve when it is short: 4 + 6 MiB exceed 8 MiB.
    Buffer six = require_value(Buffer::create(*rig.context, *memory, 6 * kMiB, MemoryUse::Device));
    CHECK(memory->reserved() == 6 * kMiB);
    CHECK(memory->spare_count() == 0);
  }
  // Larger than the whole reserve: given back at once.
  CHECK(memory->reserved() == 0);
}

namespace {

// A driver whose heap holds a single block at a time (`room` of them), of `largest` at most, whatever the
// budget says: another program took the rest of the video memory.
struct OneBlockHeap {
  static inline PFN_vkAllocateMemory allocate = nullptr;
  static inline PFN_vkFreeMemory free = nullptr;
  static inline int live = 0;
  static inline int room = 1;
  static inline VkDeviceSize largest = VK_WHOLE_SIZE;

  static VKAPI_ATTR VkResult VKAPI_CALL allocate_memory(VkDevice device, const VkMemoryAllocateInfo* info,
                                                        const VkAllocationCallbacks* callbacks,
                                                        VkDeviceMemory* memory) {
    if (live >= room || info->allocationSize > largest) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    const VkResult result = allocate(device, info, callbacks, memory);
    if (result == VK_SUCCESS) ++live;
    return result;
  }
  static VKAPI_ATTR void VKAPI_CALL free_memory(VkDevice device, VkDeviceMemory memory,
                                                const VkAllocationCallbacks* callbacks) {
    if (memory != VK_NULL_HANDLE) --live;
    free(device, memory, callbacks);
  }

  // The context's table is its own (VkContext::fn); the test swaps two of its entries and puts them back.
  explicit OneBlockHeap(VkContext& context)
      : table(const_cast<DeviceFunctions&>(context.fn())) {  // NOLINT(cppcoreguidelines-pro-type-const-cast)
    allocate = table.vkAllocateMemory;
    free = table.vkFreeMemory;
    live = 0;
    room = 1;
    largest = VK_WHOLE_SIZE;
    table.vkAllocateMemory = &allocate_memory;
    table.vkFreeMemory = &free_memory;
  }
  ~OneBlockHeap() {
    table.vkAllocateMemory = allocate;
    table.vkFreeMemory = free;
  }
  OneBlockHeap(const OneBlockHeap&) = delete;
  OneBlockHeap& operator=(const OneBlockHeap&) = delete;
  OneBlockHeap(OneBlockHeap&&) = delete;
  OneBlockHeap& operator=(OneBlockHeap&&) = delete;

  DeviceFunctions& table;
};

}  // namespace

// The budget is taken once; when the driver runs short before it, the empty blocks in reserve go back to the
// device before the request is refused.
TEST_CASE("memory: a driver out of memory gives back the reserve before refusing", "[vk_compute][memory]") {
  Rig rig = make_rig();
  OneBlockHeap heap(*rig.context);
  {
    auto memory = require_value(MemoryAllocator::create(
        *rig.context, {.block_size = kMiB, .budget = 16 * kMiB, .large_spares = 8 * kMiB}));
    {
      Buffer kept = require_value(Buffer::create(*rig.context, *memory, 4 * kMiB, MemoryUse::Device));
    }
    REQUIRE(memory->spare_count() == 1);
    auto bigger = Buffer::create(*rig.context, *memory, 6 * kMiB, MemoryUse::Device);
    REQUIRE(bigger.has_value());
    CHECK(memory->spare_count() == 0);
    CHECK(memory->reserved() == 6 * kMiB);
  }
  CHECK(OneBlockHeap::live == 0);
}

// Another program holds the card's memory: what is left is smaller than a block, and the bare chain only asks
// for a few MiB.
TEST_CASE("memory: a small request fits where a whole block does not", "[vk_compute][memory]") {
  Rig rig = make_rig();
  OneBlockHeap heap(*rig.context);
  OneBlockHeap::room = 8;
  {
    auto memory =
        require_value(MemoryAllocator::create(*rig.context, {.block_size = 16 * kMiB, .budget = 64 * kMiB}));
    OneBlockHeap::largest = 5 * kMiB;
    {
      // A quarter of a block, which the next small request shares.
      const Buffer first = require_value(Buffer::create(*rig.context, *memory, kMiB, MemoryUse::Device));
      CHECK(memory->reserved() == 4 * kMiB);
      const Buffer second = require_value(Buffer::create(*rig.context, *memory, kMiB, MemoryUse::Device));
      CHECK(memory->reserved() == 4 * kMiB);
      // Larger than a quarter of a block, or less left than that: its own size.
      const Buffer third = require_value(Buffer::create(*rig.context, *memory, 5 * kMiB, MemoryUse::Device));
      CHECK(memory->reserved() == 9 * kMiB);
      OneBlockHeap::largest = 3 * kMiB;
      const Buffer fourth = require_value(Buffer::create(*rig.context, *memory, 3 * kMiB, MemoryUse::Device));
      CHECK(memory->reserved() == 12 * kMiB);
      // What no heap holds stays refused by its name.
      require_refusal(Buffer::create(*rig.context, *memory, 6 * kMiB, MemoryUse::Device),
                      RefusalCode::GpuMemoryExhausted);
    }
    CHECK(memory->reserved() == 0);
    // Room again: whole blocks.
    OneBlockHeap::largest = VK_WHOLE_SIZE;
    const Buffer after = require_value(Buffer::create(*rig.context, *memory, kMiB, MemoryUse::Device));
    CHECK(memory->reserved() == 16 * kMiB);
  }
  CHECK(OneBlockHeap::live == 0);
}

TEST_CASE("memory: device limits within bounds", "[vk_compute][memory]") {
  Rig rig = make_rig();
  const MemoryLimits limits = device_limits(*rig.context);
  CHECK(limits.block_size == MemoryLimits{}.block_size);
  CHECK(limits.budget >= (VkDeviceSize{1} << 30U));
  CHECK(limits.budget >= limits.block_size);
}

// A mobile RTX 4050 without ReBAR: the VRAM, system memory (coherent, then cached) and the 256 MiB BAR, the
// only DEVICE_LOCAL type visible to the host; then a lazily allocated type, never taken.
TEST_CASE("memory: candidate types from the preferred to the last resort",
          "[vk_compute][memory][no_device]") {
  constexpr VkMemoryPropertyFlags kLocal = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  constexpr VkMemoryPropertyFlags kHost =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  VkPhysicalDeviceMemoryProperties p{};
  p.memoryTypeCount = 5;
  p.memoryTypes[0] = {.propertyFlags = kLocal, .heapIndex = 0};
  p.memoryTypes[1] = {.propertyFlags = kHost, .heapIndex = 1};
  p.memoryTypes[2] = {.propertyFlags = kHost | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, .heapIndex = 1};
  p.memoryTypes[3] = {.propertyFlags = kLocal | kHost, .heapIndex = 2};
  p.memoryTypes[4] = {.propertyFlags = kLocal | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT, .heapIndex = 0};
  using Types = std::vector<std::uint32_t>;
  // The BAR full, the upload moves to system memory.
  CHECK(memory_candidates(p, 0x1F, MemoryUse::Upload) == Types{3, 1, 2});
  CHECK(memory_candidates(p, 0x1F, MemoryUse::Readback) == Types{2, 1, 3});
  // Device-only stays in DEVICE_LOCAL: the VRAM, then the BAR.
  CHECK(memory_candidates(p, 0x1F, MemoryUse::Device) == Types{0, 3});
  // Without an allowed DEVICE_LOCAL type, what remains.
  CHECK(memory_candidates(p, 0x06, MemoryUse::Device) == Types{1, 2});
  CHECK(memory_candidates(p, 0x07, MemoryUse::Upload) == Types{1, 2});
  CHECK(memory_candidates(p, 0x11, MemoryUse::Upload).empty());
}

TEST_CASE("memory: budget reached refused by its name", "[vk_compute][memory]") {
  Rig rig = make_rig();
  auto memory =
      require_value(MemoryAllocator::create(*rig.context, {.block_size = kMiB, .budget = 2 * kMiB}));
  Buffer a = require_value(Buffer::create(*rig.context, *memory, 768 * kKiB, MemoryUse::Device));
  Buffer b = require_value(Buffer::create(*rig.context, *memory, 768 * kKiB, MemoryUse::Device));
  CHECK(memory->block_count() == 2);
  const auto third = Buffer::create(*rig.context, *memory, 768 * kKiB, MemoryUse::Device);
  require_refusal(third, RefusalCode::GpuMemoryExhausted);
  CHECK(third.error().detail.find("budget") != std::string::npos);
  require_refusal(Buffer::create(*rig.context, *memory, 3 * kMiB, MemoryUse::Device),
                  RefusalCode::GpuMemoryExhausted);
  // Nothing was reserved by the refusals.
  CHECK(memory->reserved() == 2 * kMiB);
}

TEST_CASE("memory: invalid limits and sizes refused", "[vk_compute][memory]") {
  Rig rig = make_rig();
  require_refusal(MemoryAllocator::create(*rig.context, {.block_size = 0, .budget = kMiB}),
                  RefusalCode::FieldOutOfRange);
  require_refusal(MemoryAllocator::create(*rig.context, {.block_size = 2 * kMiB, .budget = kMiB}),
                  RefusalCode::FieldOutOfRange);
  require_refusal(Buffer::create(*rig.context, *rig.memory, 0, MemoryUse::Device),
                  RefusalCode::FieldOutOfRange);
  Buffer buffer = make_buffer(rig, 256);
  require_refusal(buffer.view(200, 100), RefusalCode::InputMismatch);
  require_refusal(buffer.view(0, 0), RefusalCode::InputMismatch);
  const std::vector<std::byte> bytes(64);
  require_refusal(Done(upload(*rig.context, *rig.memory, buffer, 224, bytes)), RefusalCode::InputMismatch);
}

TEST_CASE("buffers: host upload and read for each usage", "[vk_compute][memory]") {
  Rig rig = make_rig();
  for (const MemoryUse use : {MemoryUse::Device, MemoryUse::Upload, MemoryUse::Readback}) {
    INFO("usage " << static_cast<int>(use));
    Buffer buffer = make_buffer(rig, 1000, use);
    CHECK((buffer.mapped() == nullptr) == (use == MemoryUse::Device));
    const std::vector<std::byte> bytes = pattern(900, static_cast<unsigned>(use));
    const std::uint64_t before = rig.context->host_waits();
    write_bytes(rig, buffer, bytes, 40);
    CHECK(read_bytes(rig, buffer, bytes.size(), 40) == bytes);
    // Only the Device usage goes through staging and an awaited submission, in each direction.
    CHECK(rig.context->host_waits() - before == (use == MemoryUse::Device ? 2U : 0U));
  }
}

TEST_CASE("RGBA16 image: both views, read back at its size", "[vk_compute][memory]") {
  Rig rig = make_rig();
  require_refusal(StorageImage::create(*rig.context, *rig.memory, 0, 4), RefusalCode::InputMismatch);
  StorageImage image = require_value(StorageImage::create(*rig.context, *rig.memory, 7, 5));
  CHECK(image.storage_view() != VK_NULL_HANDLE);
  CHECK(image.sampled_view() != VK_NULL_HANDLE);
  const std::vector<std::uint16_t> codes = require_value(read_rgba16(*rig.context, *rig.memory, image));
  CHECK(codes.size() == 7U * 5U * 4U);
}

TEST_CASE("destruction log: read from a mark, lost beyond its capacity", "[vk_compute][memory][no_device]") {
  DestroyedLog log;
  const std::uint64_t start = log.mark();
  log.note(11);
  log.note(22);
  std::vector<std::uint64_t> gone;
  const DestroyedLog::Read read = log.since(start, gone);
  CHECK(read.complete);
  CHECK(read.mark == start + 2);
  CHECK(gone == std::vector<std::uint64_t>{11, 22});
  gone.clear();
  CHECK(log.since(read.mark, gone).complete);
  CHECK(gone.empty());
  for (std::size_t i = 0; i <= DestroyedLog::kCapacity; ++i) log.note(i);
  CHECK_FALSE(log.since(read.mark, gone).complete);
}

TEST_CASE("buffers: each destruction enters the context's log", "[vk_compute][memory]") {
  Rig rig = make_rig();
  auto memory =
      require_value(MemoryAllocator::create(*rig.context, {.block_size = kMiB, .budget = 4 * kMiB}));
  std::optional<Buffer> buffer =
      require_value(Buffer::create(*rig.context, *memory, 64 * kKiB, MemoryUse::Device));
  const std::uint64_t handle = handle_word(buffer->handle());
  const std::uint64_t before = rig.context->destroyed().mark();
  buffer.reset();
  std::vector<std::uint64_t> gone;
  CHECK(rig.context->destroyed().since(before, gone).complete);
  CHECK(gone == std::vector<std::uint64_t>{handle});
}

TEST_CASE("memory: what is taken on the card, from the driver's budget", "[vk_compute][memory][no_device]") {
  VkPhysicalDeviceMemoryProperties memory{.memoryHeapCount = 3};
  memory.memoryHeaps[0] = {.size = 32'000 * kMiB};  // system memory: not the card's
  memory.memoryHeaps[1] = {.size = 256 * kMiB, .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
  memory.memoryHeaps[2] = {.size = 12'000 * kMiB, .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
  budget.heapBudget[2] = 9'000 * kMiB;  // the other programs hold the difference
  budget.heapUsage[2] = 2'000 * kMiB;
  const std::optional<gpu::HeapUse> use = gpu::heap_use(memory, budget);
  REQUIRE(use);
  CHECK(use->used == 5'000 * kMiB);
  CHECK(use->total == 12'000 * kMiB);
  // A process beyond its budget: nothing is left, the heap is full.
  budget.heapUsage[2] = 9'500 * kMiB;
  CHECK(gpu::heap_use(memory, budget)->used == 12'000 * kMiB);
  memory.memoryHeapCount = 1;
  CHECK_FALSE(gpu::heap_use(memory, budget));
}
