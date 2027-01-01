// Creation of an own device: instance, choice of the device (by UUID or the first one), compute queue, and
// useful features enabled when the device has them.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <span>
#include <string_view>
#include <vector>

#include <spdlog/logger.h>

#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/log.h"

namespace kirari::gpu::vk {
namespace {

constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";
constexpr const char* kPortabilityEnumeration = "VK_KHR_portability_enumeration";
// The base is content with Vulkan 1.3: nothing beyond it is of use yet.
constexpr std::uint32_t kMaxApiVersion = VK_API_VERSION_1_3;

// --- Device choice ---

std::string version_text(std::uint32_t version) {
  return std::format("{}.{}", VK_API_VERSION_MAJOR(version), VK_API_VERSION_MINOR(version));
}

bool has_layer(const GlobalFunctions& g, const char* name) {
  std::uint32_t count = 0;
  if (g.vkEnumerateInstanceLayerProperties(&count, nullptr) != VK_SUCCESS) return false;
  std::vector<VkLayerProperties> layers(count);
  if (g.vkEnumerateInstanceLayerProperties(&count, layers.data()) != VK_SUCCESS) return false;
  return std::ranges::any_of(layers, [name](const VkLayerProperties& l) {
    return std::strncmp(l.layerName, name, VK_MAX_EXTENSION_NAME_SIZE) == 0;
  });
}

bool has_instance_extension(const GlobalFunctions& g, const char* name) {
  std::uint32_t count = 0;
  if (g.vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) != VK_SUCCESS) return false;
  std::vector<VkExtensionProperties> extensions(count);
  if (g.vkEnumerateInstanceExtensionProperties(nullptr, &count, extensions.data()) != VK_SUCCESS)
    return false;
  return has_extension(extensions, name);
}

// The device with UUID wanted, or the first one enumerated.
std::expected<VkPhysicalDevice, Refusal> choose_device(const InstanceFunctions& fn, VkInstance instance,
                                                       const std::optional<DeviceUuid>& wanted,
                                                       std::uint32_t api) {
  std::uint32_t count = 0;
  if (auto ok = check(fn.vkEnumeratePhysicalDevices(instance, &count, nullptr), "vkEnumeratePhysicalDevices");
      !ok) {
    return std::unexpected(ok.error());
  }
  std::vector<VkPhysicalDevice> devices(count);
  if (auto ok = check(fn.vkEnumeratePhysicalDevices(instance, &count, devices.data()),
                      "vkEnumeratePhysicalDevices");
      !ok) {
    return std::unexpected(ok.error());
  }
  if (devices.empty()) return refuse(RefusalCode::DeviceUnavailable, "no Vulkan device");
  if (!wanted) return devices.front();
  std::string seen;
  for (VkPhysicalDevice device : devices) {
    const DeviceCaps caps = probe_device(fn, device, api);
    if (caps.uuid == *wanted) return device;
    seen += std::format(" {} ({})", model_text(caps), caps.device_name);
  }
  return refuse(RefusalCode::DeviceUnavailable,
                std::format("no device with the UUID asked for; present:{}", seen));
}

// A compute family: without graphics preferably (asynchronous queue), otherwise the first one.
std::expected<std::uint32_t, Refusal> compute_family(const InstanceFunctions& fn, VkPhysicalDevice device) {
  std::uint32_t count = 0;
  fn.vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  fn.vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
  std::optional<std::uint32_t> any;
  for (std::uint32_t i = 0; i < count; ++i) {
    const VkQueueFlags flags = families[i].queueFlags;
    if ((flags & VK_QUEUE_COMPUTE_BIT) == 0 || families[i].queueCount == 0) continue;
    if ((flags & VK_QUEUE_GRAPHICS_BIT) == 0) return i;
    if (!any) any = i;
  }
  if (any) return *any;
  return refuse(RefusalCode::DeviceUnavailable, "no compute queue on the device");
}

// The queues to create: the main one, at index 0 of the compute family, and those of the lanes (gpu/lanes.h),
// up to three queues; an imposed queue (benches) has no lanes, and its family is created up to its index.
struct QueuePlan {
  std::uint32_t family = 0;
  std::uint32_t index = 0;
  std::uint32_t count = 1;
  std::vector<std::uint32_t> lanes;
};

std::expected<QueuePlan, Refusal> queue_plan(const InstanceFunctions& fn, VkPhysicalDevice device,
                                             const CreateOptions& options) {
  std::uint32_t count = 0;
  fn.vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  fn.vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
  if (options.queue) {
    const auto [family, index] = *options.queue;
    if (family >= count || (families[family].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0 ||
        index >= families[family].queueCount) {
      return refuse(RefusalCode::DeviceUnavailable,
                    std::format("forced queue {}.{}: no compute queue at this index", family, index));
    }
    return QueuePlan{.family = family, .index = index, .count = index + 1, .lanes = {}};
  }
  auto family = compute_family(fn, device);
  if (!family) return std::unexpected(family.error());
  QueuePlan plan{.family = *family, .index = 0, .count = std::clamp(families[*family].queueCount, 1U, 3U)};
  for (std::uint32_t index = 1; index < plan.count; ++index) plan.lanes.push_back(index);
  if (options.alias_lanes) plan.lanes.resize(2, 0);
  return plan;
}

VkBool32 flag(bool on) {
  return on ? VK_TRUE : VK_FALSE;
}

// Validation layer callback (VK_EXT_debug_utils): each message goes to the log and to the relay; the layer
// calls from the thread of the Vulkan call, whichever it is.
VKAPI_ATTR VkBool32 VKAPI_CALL on_validation(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                             VkDebugUtilsMessageTypeFlagsEXT /*types*/,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
  auto* relay = static_cast<ValidationRelay*>(user);
  if (relay == nullptr || data == nullptr || data->pMessage == nullptr) return VK_FALSE;
  const bool error = (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0;
  const std::string message = std::format(
      "validation {}: {}", data->pMessageIdName != nullptr ? data->pMessageIdName : "", data->pMessage);
  if (relay->log) {
    if (error) {
      relay->log->error("{}", message);
    } else {
      relay->log->warn("{}", message);
    }
  }
  if (relay->sink) relay->sink(error, message);
  return VK_FALSE;
}

}  // namespace

// --- Instance ---

std::expected<std::unique_ptr<VkContext>, Refusal> VkContext::create(const CreateOptions& options) {
  std::unique_ptr<VkContext> ctx(new VkContext());
  ctx->get_instance_proc_addr_ = options.get_instance_proc_addr;
  if (ctx->get_instance_proc_addr_ == nullptr) {
    auto library = options.library ? VulkanLibrary::open(*options.library) : VulkanLibrary::open_system();
    if (!library) return std::unexpected(library.error());
    ctx->library_ = std::move(*library);
    ctx->get_instance_proc_addr_ = ctx->library_->get_instance_proc_addr();
  }
  if (auto ok = ctx->create_instance(options); !ok) return std::unexpected(ok.error());
  if (auto ok = ctx->create_device(options); !ok) return std::unexpected(ok.error());
  if (auto ok = ctx->finish_setup(); !ok) return std::unexpected(ok.error());
  ctx->log().info("device created: {}", describe(ctx->caps_));
  return ctx;
}

Done VkContext::create_instance(const CreateOptions& options) {
  auto global = load_global(get_instance_proc_addr_);
  if (!global) return std::unexpected(global.error());
  std::uint32_t loader = 0;
  if (auto ok = check(global->vkEnumerateInstanceVersion(&loader), "vkEnumerateInstanceVersion"); !ok)
    return ok;
  if (loader < kMinApiVersion) {
    return refuse(
        RefusalCode::FeatureUnavailable,
        std::format("Vulkan loader {}, {} at least", version_text(loader), version_text(kMinApiVersion)));
  }
  std::vector<const char*> layers;
  std::vector<const char*> extensions;
  bool debug_utils = false;
  if (options.validation) {
    if (!has_layer(*global, kValidationLayer)) {
      return refuse(RefusalCode::FeatureUnavailable, std::format("layer {} missing", kValidationLayer));
    }
    layers.push_back(kValidationLayer);
    validation_ = std::make_unique<ValidationRelay>(
        ValidationRelay{.log = make_logger(), .sink = options.validation_sink});
    // The loader carries VK_EXT_debug_utils since Vulkan 1.1; without it, the layer's messages go to its
    // standard output, outside the log and the relay.
    debug_utils = has_instance_extension(*global, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (debug_utils) {
      extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    } else {
      validation_->log->warn("VK_EXT_debug_utils missing: the validation layer writes to its output");
    }
  }
  // For the instance, then for everything that follows: the messages of vkCreateInstance go through the
  // pNext, those of the other calls through the messenger created afterwards.
  const VkDebugUtilsMessengerCreateInfoEXT messenger{
      .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
      .messageSeverity =
          VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
      .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
      .pfnUserCallback = on_validation,
      .pUserData = validation_.get()};
  // A driver that is not conformant (MoltenVK installed on the system) is only enumerated with the
  // portability extension; elsewhere it has no effect.
  VkInstanceCreateFlags flags = 0;
  if (has_instance_extension(*global, kPortabilityEnumeration)) {
    extensions.push_back(kPortabilityEnumeration);
    flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
  }
  const std::uint32_t api = std::min(loader, kMaxApiVersion);
  const VkApplicationInfo app{.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                              .pApplicationName = "kirari",
                              .pEngineName = "kirari vk_compute",
                              .apiVersion = api};
  const VkInstanceCreateInfo info{.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                  .pNext = debug_utils ? &messenger : nullptr,
                                  .flags = flags,
                                  .pApplicationInfo = &app,
                                  .enabledLayerCount = static_cast<std::uint32_t>(layers.size()),
                                  .ppEnabledLayerNames = layers.data(),
                                  .enabledExtensionCount = static_cast<std::uint32_t>(extensions.size()),
                                  .ppEnabledExtensionNames = extensions.data()};
  const VkResult created = global->vkCreateInstance(&info, nullptr, &instance_);
  // What a loader without any driver answers: no device, like an empty list of devices.
  if (created == VK_ERROR_INCOMPATIBLE_DRIVER) {
    return refuse(RefusalCode::DeviceUnavailable,
                  std::format("no Vulkan driver (vkCreateInstance: {})", result_name(created)));
  }
  if (auto ok = check(created, "vkCreateInstance"); !ok) return ok;
  owns_instance_ = true;
  // Destroyed without waiting for the other functions: an incomplete table does not make it leak.
  instance_fn_.vkDestroyInstance =
      reinterpret_cast<PFN_vkDestroyInstance>(get_instance_proc_addr_(instance_, "vkDestroyInstance"));
  auto fns = load_instance(get_instance_proc_addr_, instance_);
  if (!fns) return std::unexpected(fns.error());
  instance_fn_ = *fns;
  if (debug_utils) {
    auto create_messenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        get_instance_proc_addr_(instance_, "vkCreateDebugUtilsMessengerEXT"));
    destroy_messenger_ = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
        get_instance_proc_addr_(instance_, "vkDestroyDebugUtilsMessengerEXT"));
    if (create_messenger == nullptr || destroy_messenger_ == nullptr) {
      return refuse(RefusalCode::LibraryUnavailable,
                    "vkCreateDebugUtilsMessengerEXT missing from the loader");
    }
    if (auto ok = check(create_messenger(instance_, &messenger, nullptr, &messenger_),
                        "vkCreateDebugUtilsMessengerEXT");
        !ok) {
      return ok;
    }
  }
  auto device = choose_device(instance_fn_, instance_, options.device, api);
  if (!device) return std::unexpected(device.error());
  physical_device_ = *device;
  caps_ = probe_device(instance_fn_, physical_device_, api);
  if (caps_.api_version < kMinApiVersion) {
    return refuse(RefusalCode::FeatureUnavailable,
                  std::format("{}: Vulkan {}, {} at least", caps_.device_name,
                              version_text(caps_.api_version), version_text(kMinApiVersion)));
  }
  return {};
}

// --- Logical device ---

namespace {

// Paired float16 products with a float sum (Target::f16_dot2), enabled where the driver offers them.
bool mixed_dot_offered(const Features& available, std::span<const VkExtensionProperties> present) {
  return available.mixed_float_dot &&
         has_extension(present, VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME);
}

// Atomic float addition on storage buffers (the GMFSS splat), enabled where the driver offers it.
bool atomic_float_offered(const Features& available, std::span<const VkExtensionProperties> present) {
  return available.buffer_float32_atomic_add &&
         has_extension(present, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
}

}  // namespace

Done VkContext::create_device(const CreateOptions& options) {
  auto plan = queue_plan(instance_fn_, physical_device_, options);
  if (!plan) return std::unexpected(plan.error());
  queue_family_ = plan->family;
  queue_index_ = plan->index;
  lane_indices_ = plan->lanes;

  const Features available = available_features(instance_fn_, physical_device_, caps_.api_version);
  if (!available.timeline_semaphore) {
    return refuse(RefusalCode::FeatureUnavailable,
                  std::format("{}: no timeline semaphores", caps_.device_name));
  }
  const std::vector<VkExtensionProperties> present = device_extensions(instance_fn_, physical_device_);
  std::vector<const char*> extensions;
  for (const std::string& name : options.extensions) {
    if (!has_extension(present, name.c_str())) {
      return refuse(RefusalCode::FeatureUnavailable,
                    std::format("{}: extension {} missing", caps_.device_name, name));
    }
    extensions.push_back(name.c_str());
  }

  // The Vulkan memory model comes with its Device scope: enabled alone, the kernels' Device-scope atomics
  // (block_diff, flow_max) would be outside the contract (VUID 06265).
  const bool matrix = options.cooperative_matrix && available.cooperative_matrix &&
                      available.vulkan_memory_model && available.vulkan_memory_model_device_scope &&
                      has_extension(present, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  std::vector<std::string> enabled_extensions = options.extensions;
  // An extension the caller has not already asked for.
  const auto add_extension = [&](const char* name) {
    if (std::ranges::find(options.extensions, name) != options.extensions.end()) return;
    extensions.push_back(name);
    enabled_extensions.emplace_back(name);
  };
  if (matrix) add_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  // The driver's memory budget (device_limits): the extension has neither a feature nor a structure.
  if (has_extension(present, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME))
    add_extension(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
  // Compiler statistics per pipeline (registers, local and shared memory): a diagnostic tool,
  // KIRARI_AB_VK_PIPELINE_STATS=1, on a device the backend creates (tests, benches); pipeline.cpp writes
  // them.
  const bool pipeline_stats = std::getenv("KIRARI_AB_VK_PIPELINE_STATS") != nullptr &&  // env: bench
                              has_extension(present, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
  if (pipeline_stats) add_extension(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
  const bool mixed_dot = mixed_dot_offered(available, present);
  if (mixed_dot) add_extension(VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME);
  const bool atomic_float = atomic_float_offered(available, present);
  if (atomic_float) add_extension(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR stats_features{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
      .pNext = nullptr,
      .pipelineExecutableInfo = VK_TRUE};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix_features{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
      .pNext = pipeline_stats ? &stats_features : nullptr,
      .cooperativeMatrix = VK_TRUE};
  void* const tail_chain = matrix           ? static_cast<void*>(&matrix_features)
                           : pipeline_stats ? static_cast<void*>(&stats_features)
                                            : nullptr;
  VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE dot_features{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE,
      .pNext = tail_chain,
      .shaderMixedFloatDotProductFloat16AccFloat32 = VK_TRUE};
  void* const dot_chain = mixed_dot ? static_cast<void*>(&dot_features) : tail_chain;
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_features{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
      .pNext = dot_chain,
      .shaderBufferFloat32AtomicAdd = VK_TRUE};
  void* const extension_chain = atomic_float ? static_cast<void*>(&atomic_features) : dot_chain;
  VkPhysicalDeviceVulkan13Features v13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                                       .pNext = extension_chain,
                                       .subgroupSizeControl = flag(available.subgroup_size_control),
                                       .computeFullSubgroups = flag(available.compute_full_subgroups),
                                       .shaderIntegerDotProduct = flag(available.integer_dot_product)};
  VkPhysicalDeviceVulkan12Features v12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                       .pNext = extension_chain,
                                       .shaderFloat16 = flag(available.shader_float16),
                                       .shaderInt8 = flag(available.shader_int8),
                                       .timelineSemaphore = VK_TRUE,
                                       .bufferDeviceAddress = flag(available.buffer_device_address),
                                       .vulkanMemoryModel = flag(matrix),
                                       .vulkanMemoryModelDeviceScope = flag(matrix)};
  if (caps_.api_version >= VK_API_VERSION_1_3) v12.pNext = &v13;
  VkPhysicalDeviceVulkan11Features v11{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                                       .pNext = &v12,
                                       .storageBuffer16BitAccess = flag(available.storage_buffer_16bit)};
  VkPhysicalDeviceFeatures2 features{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v11};
  features.features.shaderInt16 = flag(available.shader_int16);
  features.features.shaderInt64 = flag(available.buffer_device_address);

  settle_floor_ = options.settle_floor;
  const std::vector<float> priorities(plan->count, 1.0F);
  const VkDeviceQueueCreateInfo queue{.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                      .queueFamilyIndex = queue_family_,
                                      .queueCount = plan->count,
                                      .pQueuePriorities = priorities.data()};
  const VkDeviceCreateInfo info{.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                                .pNext = &features,
                                .queueCreateInfoCount = 1,
                                .pQueueCreateInfos = &queue,
                                .enabledExtensionCount = static_cast<std::uint32_t>(extensions.size()),
                                .ppEnabledExtensionNames = extensions.data()};
  if (auto ok =
          check(instance_fn_.vkCreateDevice(physical_device_, &info, nullptr, &device_), "vkCreateDevice");
      !ok) {
    return ok;
  }
  owns_device_ = true;
  device_fn_.vkDestroyDevice =
      reinterpret_cast<PFN_vkDestroyDevice>(instance_fn_.vkGetDeviceProcAddr(device_, "vkDestroyDevice"));
  auto fns = load_device(instance_fn_, device_);
  if (!fns) return std::unexpected(fns.error());
  device_fn_ = *fns;
  caps_.enabled = features_from_chain(&features);
  caps_.extensions = std::move(enabled_extensions);
  return {};
}

}  // namespace kirari::gpu::vk
