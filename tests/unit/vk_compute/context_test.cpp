// Context: loader not found, creation and capability report, choice by UUID, adoption of a device created by
// the test, which stays the test's, and the device found again from another runtime (UUID, then PCI bus).
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/compute/functions.h"
#include "gpu/vulkan/compute/library.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/sync.h"
#include "kernels/spec/transfer.h"
#include "rig.h"
#include "transfer_kernel.h"

using namespace kirari;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;

namespace {

// A device the test creates and destroys itself, as libplacebo does for the player.
struct OwnDevice {
  VulkanLibrary library;
  GlobalFunctions global;
  InstanceFunctions instance_fn;
  DeviceFunctions device_fn;
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  std::uint32_t family = 0;
  std::uint32_t family_queues = 1;  // queues the family offers (1 on lavapipe, 16 on NVIDIA)
  std::uint32_t api = VK_API_VERSION_1_2;
  VkPhysicalDeviceVulkan12Features v12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                       .timelineSemaphore = VK_TRUE};
  VkPhysicalDeviceFeatures2 features{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v12};

  explicit OwnDevice(VulkanLibrary lib) : library(std::move(lib)) {}
  OwnDevice(const OwnDevice&) = delete;
  OwnDevice& operator=(const OwnDevice&) = delete;
  OwnDevice(OwnDevice&&) = delete;
  OwnDevice& operator=(OwnDevice&&) = delete;
  ~OwnDevice() {
    if (device != VK_NULL_HANDLE) device_fn.vkDestroyDevice(device, nullptr);
    if (instance != VK_NULL_HANDLE) instance_fn.vkDestroyInstance(instance, nullptr);
  }

  AdoptedDevice adopted() const {
    return {.get_instance_proc_addr = library.get_instance_proc_addr(),
            .instance = instance,
            .physical_device = physical,
            .device = device,
            .api_version = api,
            .queue_family = family,
            .queue_index = 0,
            .features = &features,
            .extensions = {}};
  }
};

// Vulkan 1.2 instance, first device, first compute family, timeline enabled.
std::unique_ptr<OwnDevice> own_device() {
  auto library = VulkanLibrary::open_system();
  if (!library) SKIP("no Vulkan: " << describe(library.error()));
  auto own = std::make_unique<OwnDevice>(std::move(*library));
  own->global = require_value(load_global(own->library.get_instance_proc_addr()));
  const VkApplicationInfo app{.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = own->api};
  const VkInstanceCreateInfo info{.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
  const VkResult created = own->global.vkCreateInstance(&info, nullptr, &own->instance);
  if (created == VK_ERROR_INCOMPATIBLE_DRIVER) SKIP("no Vulkan driver");
  REQUIRE(created == VK_SUCCESS);
  own->instance_fn = require_value(load_instance(own->library.get_instance_proc_addr(), own->instance));
  std::uint32_t count = 1;
  const VkResult listed = own->instance_fn.vkEnumeratePhysicalDevices(own->instance, &count, &own->physical);
  if (count == 0 || own->physical == VK_NULL_HANDLE) SKIP("no Vulkan device");
  REQUIRE((listed == VK_SUCCESS || listed == VK_INCOMPLETE));
  std::uint32_t families = 0;
  own->instance_fn.vkGetPhysicalDeviceQueueFamilyProperties(own->physical, &families, nullptr);
  std::vector<VkQueueFamilyProperties> props(families);
  own->instance_fn.vkGetPhysicalDeviceQueueFamilyProperties(own->physical, &families, props.data());
  const auto compute = std::ranges::find_if(
      props, [](const VkQueueFamilyProperties& p) { return (p.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0; });
  REQUIRE(compute != props.end());
  own->family = static_cast<std::uint32_t>(compute - props.begin());
  own->family_queues = compute->queueCount;
  const float priority = 1.0F;
  const VkDeviceQueueCreateInfo queue{.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                      .queueFamilyIndex = own->family,
                                      .queueCount = 1,
                                      .pQueuePriorities = &priority};
  const VkDeviceCreateInfo device{.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                                  .pNext = &own->features,
                                  .queueCreateInfoCount = 1,
                                  .pQueueCreateInfos = &queue};
  REQUIRE(own->instance_fn.vkCreateDevice(own->physical, &device, nullptr, &own->device) == VK_SUCCESS);
  own->device_fn = require_value(load_device(own->instance_fn, own->device));
  return own;
}

// The loader of a machine without any Vulkan driver: it answers everything except the creation of an
// instance.
PFN_vkVoidFunction VKAPI_CALL driverless_proc_addr(VkInstance /*instance*/, const char* name) {
  const PFN_vkEnumerateInstanceVersion version = [](std::uint32_t* out) {
    *out = VK_API_VERSION_1_3;
    return VK_SUCCESS;
  };
  const PFN_vkEnumerateInstanceExtensionProperties extensions =
      [](const char* /*layer*/, std::uint32_t* count, VkExtensionProperties* /*out*/) {
        *count = 0;
        return VK_SUCCESS;
      };
  const PFN_vkEnumerateInstanceLayerProperties layers = [](std::uint32_t* count, VkLayerProperties* /*out*/) {
    *count = 0;
    return VK_SUCCESS;
  };
  const PFN_vkCreateInstance create = [](const VkInstanceCreateInfo* /*info*/,
                                         const VkAllocationCallbacks* /*allocator*/,
                                         VkInstance* /*out*/) { return VK_ERROR_INCOMPATIBLE_DRIVER; };
  const std::string_view wanted(name);
  if (wanted == "vkEnumerateInstanceVersion") return reinterpret_cast<PFN_vkVoidFunction>(version);
  if (wanted == "vkEnumerateInstanceExtensionProperties")
    return reinterpret_cast<PFN_vkVoidFunction>(extensions);
  if (wanted == "vkEnumerateInstanceLayerProperties") return reinterpret_cast<PFN_vkVoidFunction>(layers);
  if (wanted == "vkCreateInstance") return reinterpret_cast<PFN_vkVoidFunction>(create);
  return nullptr;
}

}  // namespace

TEST_CASE("loader: Vulkan library not found or without vkGetInstanceProcAddr",
          "[vk_compute][context][no_device]") {
  const std::filesystem::path missing = "/nonexistent/kirari/libvulkan-fake.so.1";
  require_refusal(VulkanLibrary::open(missing), RefusalCode::LibraryUnavailable);
  require_refusal(VkContext::create({.library = missing}), RefusalCode::LibraryUnavailable);
  // A real shared library, built for the test, that does not export the entry point.
  const std::filesystem::path fake = KIRARI_TEST_FAKE_VULKAN;
  REQUIRE(std::filesystem::exists(fake));
  require_refusal(VulkanLibrary::open(fake), RefusalCode::LibraryUnavailable);
  require_refusal(VkContext::create({.library = fake}), RefusalCode::LibraryUnavailable);
  require_refusal(load_global(nullptr), RefusalCode::LibraryUnavailable);
}

TEST_CASE("context: a loader without a driver is a missing device", "[vk_compute][context][no_device]") {
  const auto refused = VkContext::create({.get_instance_proc_addr = &driverless_proc_addr});
  require_refusal(refused, RefusalCode::DeviceUnavailable);
  CHECK(refused.error().detail.find("VK_ERROR_INCOMPATIBLE_DRIVER") != std::string::npos);
}

namespace {

// A text that reaches kirari.log, which a user pastes on a public page: the card's model, never the UUID,
// which an NVIDIA card has to itself.
void check_names_the_model(const std::string& text, const DeviceCaps& caps) {
  INFO(text);
  std::string uuid;
  for (const std::uint8_t byte : caps.uuid) uuid += std::format("{:02x}", byte);
  CHECK(text.contains(caps.device_name));
  CHECK(text.contains(std::format("{:04x}:{:04x}", caps.vendor_id, caps.device_id)));
  CHECK_FALSE(text.contains(uuid));
}

}  // namespace

TEST_CASE("context: device created, compute queue, capabilities reported", "[vk_compute][context]") {
  Rig rig = make_rig();
  const VkContext& ctx = *rig.context;
  const DeviceCaps& caps = ctx.caps();
  CHECK(ctx.owns_device());
  CHECK(ctx.queue() != VK_NULL_HANDLE);
  CHECK(caps.api_version >= kMinApiVersion);
  CHECK(caps.enabled.timeline_semaphore);
  CHECK(caps.uuid != DeviceUuid{});
  CHECK(caps.max_push_constants >= 128);
  CHECK(caps.max_workgroup_invocations >= 256);
  const std::string report = describe(caps);
  INFO(report);
  check_names_the_model(report, caps);
  CHECK(report.find("timeline") != std::string::npos);
  if (caps.pci) CHECK(report.find(pci_text(*caps.pci)) != std::string::npos);
  CHECK(ctx.host_waits() == 0);
}

TEST_CASE("context: device chosen by UUID, unknown UUID refused", "[vk_compute][context]") {
  Rig rig = make_rig();
  const DeviceUuid uuid = rig.context->uuid();
  auto same = require_value(VkContext::create({.device = uuid}));
  CHECK(same->uuid() == uuid);
  CHECK(same->caps().device_name == rig.context->caps().device_name);

  DeviceUuid unknown{};
  unknown.fill(0xEE);
  const auto refused = VkContext::create({.device = unknown});
  require_refusal(refused, RefusalCode::DeviceUnavailable);
  check_names_the_model(refused.error().detail, rig.context->caps());
}

TEST_CASE("context: validation layer requested", "[vk_compute][context]") {
  Rig rig = make_rig();
  auto validated = VkContext::create({.validation = true});
  if (!validated) {
    // The layer is not installed everywhere: its absence is a named refusal, not a success.
    require_refusal(validated, RefusalCode::FeatureUnavailable);
    CHECK(validated.error().detail.find("VK_LAYER_KHRONOS_validation") != std::string::npos);
  } else {
    CHECK((*validated)->caps().enabled.timeline_semaphore);
  }
}

// A VkBufferCreateInfo without usage violates VUID-VkBufferCreateInfo-usage-requiredbitmask: the layer tells
// the callback, with error, and the call continues (the callback returns VK_FALSE).
TEST_CASE("context: the validation layer names an error in the callback", "[vk_compute][context]") {
  Rig rig = make_rig();
  std::mutex mutex;
  std::vector<std::pair<bool, std::string>> received;
  auto validated =
      VkContext::create({.validation = true, .validation_sink = [&](bool error, std::string_view message) {
                           const std::lock_guard lock(mutex);
                           received.emplace_back(error, std::string(message));
                         }});
  if (!validated) {
    require_refusal(validated, RefusalCode::FeatureUnavailable);
    SKIP("validation layer missing: " << describe(validated.error()));
  }
  VkContext& ctx = **validated;
  const VkBufferCreateInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                .size = 64,
                                .usage = 0,
                                .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
  VkBuffer buffer = VK_NULL_HANDLE;
  const VkResult result = ctx.fn().vkCreateBuffer(ctx.device(), &info, nullptr, &buffer);
  if (result == VK_SUCCESS && buffer != VK_NULL_HANDLE)
    ctx.fn().vkDestroyBuffer(ctx.device(), buffer, nullptr);
  const std::lock_guard lock(mutex);
  const auto error = std::ranges::find_if(received, [](const auto& m) { return m.first; });
  REQUIRE(error != received.end());
  CHECK(error->second.find("usage") != std::string::npos);
}

TEST_CASE("context: missing device extension refused", "[vk_compute][context]") {
  Rig rig = make_rig();
  require_refusal(VkContext::create({.extensions = {"VK_KIRARI_extension_nonexistent"}}),
                  RefusalCode::FeatureUnavailable);
}

TEST_CASE("adoption: the test's device used then left intact", "[vk_compute][context]") {
  const std::unique_ptr<OwnDevice> own = own_device();
  int locks = 0;
  int unlocks = 0;
  AdoptedDevice adopted = own->adopted();
  adopted.lock_queue = [&locks] { ++locks; };
  adopted.unlock_queue = [&unlocks] { ++unlocks; };
  {
    Rig rig;
    rig.context = require_value(VkContext::adopt(std::move(adopted)));
    CHECK_FALSE(rig.context->owns_device());
    CHECK(rig.context->device() == own->device);
    CHECK(rig.context->caps().enabled.timeline_semaphore);
    rig.memory = require_value(MemoryAllocator::create(*rig.context));
    rig.pipelines = require_value(PipelineCache::create(*rig.context));
    rig.runner.emplace(*rig.context, *rig.pipelines);

    // A complete kernel on the adopted device: the primaries conversion, exact in float.
    const kernels::RgbImage image = synthetic_rgb(8, 6, 3);
    TensorBuffer src = upload_rgb(rig, image, Precision::F32);
    TensorBuffer dst = tensor_target(rig, 8, 6, 3, Precision::F32);
    record_and_run(
        rig, [&](Recorder& r) { return transfer(rig, r, TransferOp::Bt709ToBt2020, src.view, dst.view); });
    // The output compared with the matrix applied on the host: an adopted device that launched nothing would
    // leave the target as it is.
    kernels::RgbImage expected = image;
    const kernels::Mat3& m = kernels::kBt709ToBt2020;
    for (int y = 0; y < 6; ++y)
      for (int x = 0; x < 8; ++x)
        for (int c = 0; c < 3; ++c)
          expected.planes[static_cast<std::size_t>(c)].at(x, y) = static_cast<float>(
              m.at(c, 0) * image.planes[0].at(x, y) + m.at(c, 1) * image.planes[1].at(x, y) +
              m.at(c, 2) * image.planes[2].at(x, y));
    CHECK(max_abs_diff(download_rgb(rig, dst), expected) < 1e-5F);
    CHECK(locks > 0);
    CHECK(locks == unlocks);
  }
  // The context destroyed, the device still belongs to the test.
  CHECK(own->device_fn.vkDeviceWaitIdle(own->device) == VK_SUCCESS);
  auto semaphore = create_timeline(own->device_fn, own->device, 0);
  REQUIRE(semaphore);
  own->device_fn.vkDestroySemaphore(own->device, *semaphore, nullptr);
}

TEST_CASE("adoption: incomplete device, version, timeline or queue refused", "[vk_compute][context]") {
  const std::unique_ptr<OwnDevice> own = own_device();
  AdoptedDevice no_device = own->adopted();
  no_device.device = VK_NULL_HANDLE;
  require_refusal(VkContext::adopt(no_device), RefusalCode::DeviceUnavailable);

  AdoptedDevice old = own->adopted();
  old.api_version = VK_API_VERSION_1_1;
  require_refusal(VkContext::adopt(old), RefusalCode::FeatureUnavailable);

  AdoptedDevice no_timeline = own->adopted();
  no_timeline.features = nullptr;
  require_refusal(VkContext::adopt(no_timeline), RefusalCode::FeatureUnavailable);

  AdoptedDevice bad_family = own->adopted();
  bad_family.queue_family = 99;
  require_refusal(VkContext::adopt(bad_family), RefusalCode::DeviceUnavailable);

  AdoptedDevice bad_queue = own->adopted();
  bad_queue.queue_index = own->family_queues;  // first queue outside the family
  require_refusal(VkContext::adopt(bad_queue), RefusalCode::DeviceUnavailable);
}

TEST_CASE("Pipeline cache: a damaged file or one from another device is not given to the driver",
          "[vk][no_device]") {
  // A 32-byte VkPipelineCacheHeaderVersionOne header (device 0x10de:0x2782, cache UUID 7…7), then data.
  std::vector<std::byte> driver(48, std::byte{7});
  const std::array<std::uint32_t, 4> head{32, VK_PIPELINE_CACHE_HEADER_VERSION_ONE, 0x10de, 0x2782};
  std::memcpy(driver.data(), head.data(), sizeof(head));
  kirari::gpu::vk::DeviceUuid uuid{};
  uuid.fill(7);
  const std::vector<std::byte> file = kirari::gpu::vk::seal_pipeline_cache(driver);
  CHECK(kirari::gpu::vk::open_pipeline_cache(file, 0x10de, 0x2782, uuid).size() == driver.size());
  CHECK(kirari::gpu::vk::open_pipeline_cache(file, 0x1002, 0x2782, uuid).empty());
  CHECK(kirari::gpu::vk::open_pipeline_cache(std::span(file).first(file.size() - 1), 0x10de, 0x2782, uuid)
            .empty());
  std::vector<std::byte> damaged = file;
  damaged.at(40) = std::byte{8};
  CHECK(kirari::gpu::vk::open_pipeline_cache(damaged, 0x10de, 0x2782, uuid).empty());
  // Same device, other driver: its cache UUID differs, the bytes are not given back to it.
  kirari::gpu::vk::DeviceUuid other = uuid;
  other[15] = 8;
  CHECK(kirari::gpu::vk::open_pipeline_cache(file, 0x10de, 0x2782, other).empty());
}

TEST_CASE("context: device lost, submissions refused as DeviceLost (P2.8)", "[vk_compute][context]") {
  CHECK(kirari::gpu::vk::check(VK_ERROR_DEVICE_LOST, "call").error().code == RefusalCode::DeviceLost);
  Rig rig = make_rig();
  VkContext& ctx = *rig.context;
  REQUIRE(ctx.run_once([](VkCommandBuffer) {}));
  // Like a vkQueueSubmit that would have returned VK_ERROR_DEVICE_LOST.
  CHECK_FALSE(ctx.observe(VK_ERROR_DEVICE_LOST, "vkQueueSubmit"));
  CHECK(ctx.lost());
  require_refusal(ctx.run_once([](VkCommandBuffer) {}), RefusalCode::DeviceLost);
}

TEST_CASE("context: GPU held as stalled, then re-armed when it caught up (P2.16)", "[vk_compute][context]") {
  const Rig rig = make_rig({.settle_floor = std::chrono::milliseconds(50)});
  VkContext* const ctx = rig.context.get();
  CHECK(ctx->settle_timeout() >= std::chrono::milliseconds(50));
  auto timeline = require_value(TimelineSemaphore::create(*ctx));
  CHECK_FALSE(ctx->settle(timeline.at(1)));  // never signalled: the long submission
  CHECK(ctx->stalled());
  REQUIRE(timeline.signal(1));  // the GPU has finished since
  CHECK(ctx->settle(timeline.at(1)));
  CHECK_FALSE(ctx->stalled());
}

// A GPU taken as stuck also keeps its pipelines, modules and caches (a recording whose end of life waited in
// vain may still use them). The test only sees the absence of crashes and of validation layer refusals; the
// guard is that of the buffers (buffer.cpp), placed here in both destructors. What the stuck GPU did not let
// be destroyed is handed to the context (retire) and freed at its end once the GPU has caught up: the test
// leaks nothing.
TEST_CASE("context: a stalled GPU leaves the pipelines in place, destruction touches nothing",
          "[vk_compute][context]") {
  const Rig rig = make_rig({.settle_floor = std::chrono::milliseconds(50)});
  VkContext* const ctx = rig.context.get();
  auto timeline = require_value(TimelineSemaphore::create(*ctx));
  {
    auto cache = require_value(kirari::gpu::vk::PipelineCache::create(*ctx));
    REQUIRE(cache->get({.shader = "transfer",
                        .constants = {},
                        .buffers = 2,
                        .images = 0,
                        .push_bytes = 32,
                        .spirv = transfer_spirv("transfer")}));
    CHECK(cache->size() == 1);
    CHECK_FALSE(ctx->settle(timeline.at(1)));
    REQUIRE(ctx->stalled());
  }  // ~PipelineCache and ~Pipeline with stalled() true: nothing is destroyed, nothing crashes
  CHECK(ctx->retired() == 2);  // the pipelines (one, under the cache) then the cache and its modules
  REQUIRE(timeline.signal(1));
  CHECK(ctx->settle(timeline.at(1)));
  CHECK_FALSE(ctx->stalled());
}
