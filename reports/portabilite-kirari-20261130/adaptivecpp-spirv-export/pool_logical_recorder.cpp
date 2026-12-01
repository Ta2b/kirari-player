// Qualification privée du vrai Recorder RC11, device Vulkan externe et logique SSBO.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/functions.h"
#include "gpu/vulkan/compute/library.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"

namespace {
namespace fs = std::filesystem;
namespace vk = kirari::gpu::vk;
using kirari::Refusal;
using Bytes = std::vector<std::byte>;
constexpr vk::DeviceUuid kUuid{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                               0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};
constexpr std::size_t kGuard = 64;

void need(bool valid, std::string_view what) {
  if (!valid) throw std::runtime_error(std::string(what));
}
void ck(VkResult result, std::string_view what) {
  if (result != VK_SUCCESS) throw std::runtime_error(std::string(what) + " VkResult=" + std::to_string(result));
}
template <class T> T take(std::expected<T, Refusal> value) {
  if (!value) throw std::runtime_error(value.error().detail);
  return std::move(*value);
}
void done(std::expected<void, Refusal> value) {
  if (!value) throw std::runtime_error(value.error().detail);
}

Bytes read(const fs::path& path) {
  Bytes data(fs::file_size(path));
  std::ifstream f(path, std::ios::binary);
  need(bool(f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()))), "read");
  return data;
}

// Device possédé par le témoin, jamais par VkContext::adopt ; la chaîne des
// features passée à l'adoption est celle exacte de vkCreateDevice.
struct External {
  vk::VulkanLibrary library = take(vk::VulkanLibrary::open_system());
  PFN_vkGetInstanceProcAddr entry = library.get_instance_proc_addr();
  vk::InstanceFunctions instance_fn{};
  PFN_vkDestroyInstance destroy_instance{};
  PFN_vkDestroyDevice destroy_device{};
  VkInstance instance{};
  VkPhysicalDevice physical{};
  VkDevice device{};
  std::uint32_t family{};
  VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
  VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};

  External() = default;
  External(const External&) = delete;
  External& operator=(const External&) = delete;
  ~External() {
    if (device && destroy_device) destroy_device(device, nullptr);
    if (instance && destroy_instance) destroy_instance(instance, nullptr);
  }
  void open() {
    auto global = take(vk::load_global(entry));
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    const VkInstanceCreateInfo ci{.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    ck(global.vkCreateInstance(&ci, nullptr, &instance), "vkCreateInstance");
    destroy_instance = reinterpret_cast<PFN_vkDestroyInstance>(entry(instance, "vkDestroyInstance"));
    instance_fn = take(vk::load_instance(entry, instance));
    std::uint32_t n = 0;
    ck(instance_fn.vkEnumeratePhysicalDevices(instance, &n, nullptr), "enumerate count");
    std::vector<VkPhysicalDevice> devices(n);
    ck(instance_fn.vkEnumeratePhysicalDevices(instance, &n, devices.data()), "enumerate devices");
    VkPhysicalDeviceProperties props{};
    for (auto pd : devices) {
      VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
      VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
      instance_fn.vkGetPhysicalDeviceProperties2(pd, &p);
      if (std::ranges::equal(kUuid, id.deviceUUID)) {
        need(!physical, "duplicate UUID");
        physical = pd;
        props = p.properties;
      }
    }
    need(physical && props.apiVersion >= VK_API_VERSION_1_3 &&
             std::string_view(props.deviceName) == "NVIDIA GeForce RTX 4070 Ti", "RTX 4070 Ti UUID exact");
    std::uint32_t qn = 0;
    instance_fn.vkGetPhysicalDeviceQueueFamilyProperties(physical, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> queues(qn);
    instance_fn.vkGetPhysicalDeviceQueueFamilyProperties(physical, &qn, queues.data());
    bool found = false;
    for (std::uint32_t i = 0; i < qn; ++i) {
      if (queues[i].queueCount && (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
        family = i;
        found = true;
        break;
      }
    }
    need(found, "compute queue");
    instance_fn.vkGetPhysicalDeviceFeatures2(physical, &features);
    need(features.features.shaderInt64 && features.features.shaderInt16 && v12.shaderFloat16 &&
             v11.storageBuffer16BitAccess && v12.timelineSemaphore, "required external VkDevice features");
    need(props.limits.maxComputeWorkGroupInvocations >= 256 && props.limits.maxComputeWorkGroupSize[0] >= 16 &&
             props.limits.maxComputeWorkGroupSize[1] >= 16 && props.limits.maxPushConstantsSize >= 8,
         "dispatch hardware limits");
    // Reset all feature bits; activate exactly those required by shader + Recorder.
    v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12.bufferDeviceAddress = VK_FALSE;
    v12.shaderFloat16 = VK_TRUE;
    v12.timelineSemaphore = VK_TRUE;
    v11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
    v11.storageBuffer16BitAccess = VK_TRUE;
    features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
    features.features.shaderInt16 = VK_TRUE;
    features.features.shaderInt64 = VK_TRUE;
    constexpr float priority = 1.F;
    const VkDeviceQueueCreateInfo qi{.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                    .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
    const VkDeviceCreateInfo di{.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                                .pNext = &features, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi};
    ck(instance_fn.vkCreateDevice(physical, &di, nullptr, &device), "vkCreateDevice");
    destroy_device = reinterpret_cast<PFN_vkDestroyDevice>(instance_fn.vkGetDeviceProcAddr(device, "vkDestroyDevice"));
    need(destroy_device != nullptr && !v12.bufferDeviceAddress && features.features.shaderInt64,
         "BDA off / Int64 enabled on exact external device");
  }
  std::unique_ptr<vk::VkContext> adopt() const {
    return take(vk::VkContext::adopt({.get_instance_proc_addr = entry, .instance = instance,
                                     .physical_device = physical, .device = device,
                                     .api_version = VK_API_VERSION_1_3, .queue_family = family,
                                     .queue_index = 0, .features = &features}));
  }
};

struct Push {
  std::uint32_t height, width;
};
static_assert(sizeof(Push) == 8 && offsetof(Push, height) == 0 && offsetof(Push, width) == 4);
}  // namespace

int main(int argc, char** argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << "pool-recorder --authorized-owner SPV FIXTURE SYCL_REFERENCE\n";
    return 0;
  }
  need(argc == 5 && std::string_view(argv[1]) == "--authorized-owner", "explicit authorization");
  const auto code = read(argv[2]);
  need(code.size() >= 20 && code.size() % 4 == 0, "SPIR-V length");
  std::vector<std::uint32_t> words(code.size() / 4);
  std::memcpy(words.data(), code.data(), code.size());
  need(words[0] == 0x07230203, "SPIR-V magic");
  const auto fixture = fs::path(argv[3]);
  const auto shape = read(fixture / "shape.u32");
  need(shape.size() == 32, "shape size");
  std::array<std::uint32_t, 8> dims{};
  std::memcpy(dims.data(), shape.data(), shape.size());
  const auto w = dims[0], h = dims[1];
  const auto elements = std::size_t{3} * w * h;
  need((w == 16 && h == 16) || (w == 22 && h == 18) || (w == 960 && h == 540), "fixed fixture");
  const auto source = read(fixture / "input.f16");
  const auto oracle = read(fixture / "pool.ref.f16");
  need(oracle == read(argv[4]) && oracle.size() == 2 * elements && source.size() >= 8 * elements &&
           source.size() % 4 == 0 && oracle.size() % 4 == 0, "CPU/SYCL exact input/output contract");

  External external;
  external.open();
  auto context = external.adopt();
  need(!context->owns_device() && context->uuid() == kUuid && context->caps().enabled.timeline_semaphore &&
           context->caps().enabled.shader_int16 && context->caps().enabled.shader_float16 &&
           context->caps().enabled.storage_buffer_16bit, "adopted features / device identity");
  need(context->caps().min_storage_buffer_alignment && kGuard % context->caps().min_storage_buffer_alignment == 0,
       "descriptor guard alignment");
  auto memory = take(vk::MemoryAllocator::create(*context));
  auto cache = take(vk::PipelineCache::create(*context));
  const vk::PipelineDesc desc{.shader = "sycl_pool_logical_main_private", .buffers = 2,
                               .push_bytes = sizeof(Push), .spirv = words};
  const auto* pipeline = take(cache->get(desc));
  need(pipeline == take(cache->get(desc)) && cache->size() == 1 && cache->shader_modules() == 1,
       "PipelineCache reuse");
  const auto xbytes = source.size() + 2 * kGuard, ybytes = oracle.size() + 2 * kGuard;
  auto x = take(vk::Buffer::create(*context, *memory, xbytes, vk::MemoryUse::Device));
  auto y = take(vk::Buffer::create(*context, *memory, ybytes, vk::MemoryUse::Device));
  Bytes source_guarded(xbytes, std::byte{0xa5});
  std::copy(source.begin(), source.end(), source_guarded.begin() + kGuard);
  done(vk::upload(*context, *memory, x, 0, source_guarded));
  const std::array views{take(x.view(kGuard, source.size())), take(y.view(kGuard, oracle.size()))};
  const Push push{h, w};
  auto recorder = take(vk::Recorder::begin(*context, *memory));
  // Every replay poisons all output, then dispatches one real shader through Recorder.
  done(recorder.fill(y.view(), 0x7e7e7e7e));
  done(recorder.dispatch(*pipeline, views, {}, std::as_bytes(std::span{&push, 1}),
                         {(w + 15U) / 16U, (h + 15U) / 16U, 1U}));
  auto recording = take(recorder.finish());
  need(recording->finished() && recording->dispatches() == 1 && recording->barriers() >= 1,
       "Recorder dispatch and fill dependency");
  Bytes output(ybytes), read_source(xbytes);
  for (int i = 0; i < 2; ++i) {
    done(context->submit(*recording));
    done(context->wait_on_host(recording->last_run()));
    need(recording->idle(), "recording complete before readback");
    done(vk::download(*context, *memory, y, 0, output));
    done(vk::download(*context, *memory, x, 0, read_source));
    const std::span<const std::byte> bytes(output);
    need(std::ranges::equal(oracle, bytes.subspan(kGuard, oracle.size())) && read_source == source_guarded &&
             std::ranges::all_of(bytes.first(kGuard), [](auto b) { return b == std::byte{0x7e}; }) &&
             std::ranges::all_of(bytes.last(kGuard), [](auto b) { return b == std::byte{0x7e}; }),
         "oracle and canaries exact");
  }
  need(recording->submitted() == 2 && !context->owns_device() && cache->size() == 1, "reuse and ownership");
  std::cout << "PASS RC11 Recorder " << w << 'x' << h << ' ' << elements
            << " half codes exact x2, both boundaries + source unchanged; BDA=OFF Int64=ON, "
            << "cache=1 modules=1 dispatches=" << recording->dispatches() << " barriers=" << recording->barriers()
            << " submissions=" << recording->submitted() << " source_readonly=" << pipeline->reads_only(0) << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << "REFUS " << e.what() << '\n';
  return 1;
}
