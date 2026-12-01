// Sonde de parité du shader seul. Le mode check ne crée aucune instance Vulkan.
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <vulkan/vulkan.h>

namespace {

using UInt = std::uint32_t;
using Path = std::filesystem::path;
using Bytes = std::vector<std::byte>;
using Uuid = std::array<std::uint8_t, VK_UUID_SIZE>;

void need(bool valid, std::string_view message) {
  if (!valid) throw std::runtime_error(std::string(message));
}

void check(VkResult result, std::string_view call) {
  if (result != VK_SUCCESS)
    throw std::runtime_error(std::string(call) + " (VkResult " + std::to_string(result) + ")");
}

template <typename T>
T info(VkStructureType type, void* next = nullptr) {
  T data{};
  data.sType = type;
  data.pNext = next;
  return data;
}

UInt number(std::string_view text, int base = 10) {
  UInt value = 0;
  auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
  need(error == std::errc{} && end == text.data() + text.size(), "nombre invalide");
  return value;
}

Uuid uuid(std::string_view text) {
  Uuid result{};
  need(text.size() == result.size() * 2, "UUID nécessaire en 32 caractères hexadécimaux");
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = static_cast<std::uint8_t>(number(text.substr(i * 2, 2), 16));
  return result;
}

Bytes read(const Path& path, std::size_t bytes) {
  need(std::filesystem::file_size(path) == bytes, "taille incorrecte : " + path.string());
  Bytes data(bytes);
  std::ifstream file(path, std::ios::binary);
  need(bool(file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes))),
       "lecture incomplète : " + path.string());
  return data;
}

struct Fixture {
  std::array<UInt, 2> shape;
  UInt channels;
  bool acc16;
  std::vector<UInt> shader;
  std::array<Bytes, 3> input;

  static Fixture load(std::span<char*> args) {
    const UInt width = number(args[0]);
    const UInt height = number(args[1]);
    const UInt channels = number(args[2]);
    const std::string_view profile = args[3];
    need(width > 0 && width <= 16384 && height > 0 && height <= 16384, "dimensions hors plage");
    need(channels == 48 || channels == 64, "C48/C64 requis");
    need(profile == "a16" || profile == "a32", "profil a16/a32 requis");
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    need(pixels * channels <= std::numeric_limits<UInt>::max(), "indices NHWC hors uint32");
    const std::size_t shader_bytes = std::filesystem::file_size(args[4]);
    need(shader_bytes >= 5 * sizeof(UInt) && shader_bytes <= 65536 && shader_bytes % sizeof(UInt) == 0,
         "taille SPIR-V invalide");
    const Bytes code = read(args[4], shader_bytes);
    std::vector<UInt> words(shader_bytes / sizeof(UInt));
    std::memcpy(words.data(), code.data(), code.size());
    need(words[0] == 0x07230203, "en-tête SPIR-V invalide");
    const Path directory = args[5];
    return {{width, height},
            channels,
            profile == "a16",
            std::move(words),
            {read(directory / "input.f16", pixels * channels * 2),
             read(directory / "weights.f16", 12u * channels * channels * 2u),
             read(directory / "bias.f32", channels * 4u)}};
  }
};

struct Buffer {
  VkDevice device{};
  VkBuffer buffer{};
  VkDeviceMemory memory{};
  void* mapped{};
  VkDeviceSize size{};

  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
    if (mapped) vkUnmapMemory(device, memory);
    if (buffer) vkDestroyBuffer(device, buffer, nullptr);
    if (memory) vkFreeMemory(device, memory, nullptr);
  }

  void create(VkDevice dev, const VkPhysicalDeviceMemoryProperties& properties, VkDeviceSize bytes) {
    device = dev;
    size = bytes;
    auto specification = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    specification.size = size;
    specification.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    specification.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device, &specification, nullptr, &buffer), "vkCreateBuffer");
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, buffer, &requirements);
    constexpr VkMemoryPropertyFlags coherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    UInt memory_type = 0;
    for (; memory_type < properties.memoryTypeCount; ++memory_type) {
      if ((requirements.memoryTypeBits & (1u << memory_type)) &&
          (properties.memoryTypes[memory_type].propertyFlags & coherent) == coherent)
        break;
    }
    need(memory_type < properties.memoryTypeCount, "mémoire visible et cohérente nécessaire");
    auto allocation = info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = memory_type;
    check(vkAllocateMemory(device, &allocation, nullptr, &memory), "vkAllocateMemory");
    check(vkBindBufferMemory(device, buffer, memory, 0), "vkBindBufferMemory");
    check(vkMapMemory(device, memory, 0, size, 0, &mapped), "vkMapMemory");
  }
};

struct Context {
  VkInstance instance{};
  VkPhysicalDevice physical{};
  VkDevice device{};
  VkQueue queue{};
  UInt queue_family{};
  VkDescriptorSetLayout descriptor_layout{};
  VkDescriptorPool descriptors{};
  VkPipelineLayout pipeline_layout{};
  VkShaderModule shader{};
  VkPipeline pipeline{};
  VkCommandPool commands{};
  VkFence fence{};

  ~Context() {
    if (fence) vkDestroyFence(device, fence, nullptr);
    if (commands) vkDestroyCommandPool(device, commands, nullptr);
    if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
    if (shader) vkDestroyShaderModule(device, shader, nullptr);
    if (pipeline_layout) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
    if (descriptors) vkDestroyDescriptorPool(device, descriptors, nullptr);
    if (descriptor_layout) vkDestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
    if (device) vkDestroyDevice(device, nullptr);
    if (instance) vkDestroyInstance(instance, nullptr);
  }

  void open(const Uuid& wanted, const Fixture& fixture) {
    auto application = info<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    application.pApplicationName = "Kirari SPAN vertical parity";
    application.apiVersion = VK_API_VERSION_1_3;
    auto create = info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    create.pApplicationInfo = &application;
    check(vkCreateInstance(&create, nullptr, &instance), "vkCreateInstance");
    UInt count = 0;
    check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "vkEnumeratePhysicalDevices (taille)");
    need(count > 0, "aucun GPU Vulkan");
    std::vector<VkPhysicalDevice> devices(count);
    check(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "vkEnumeratePhysicalDevices");
    auto matrix_properties = info<VkPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR);
    auto subgroup = info<VkPhysicalDeviceSubgroupSizeControlProperties>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, &matrix_properties);
    auto id = info<VkPhysicalDeviceIDProperties>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, &subgroup);
    auto properties = info<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id);
    for (VkPhysicalDevice candidate : devices) {
      vkGetPhysicalDeviceProperties2(candidate, &properties);
      if (std::ranges::equal(id.deviceUUID, wanted)) {
        physical = candidate;
        break;
      }
    }
    need(physical != VK_NULL_HANDLE, "UUID Vulkan absent");
    const auto& limits = properties.properties.limits;
    const UInt groups = fixture.channels / 16u;
    const UInt shared = fixture.channels * 34u * 6u * 2u + groups * 16u * 16u * 4u;
    need(properties.properties.apiVersion >= VK_API_VERSION_1_3 && subgroup.minSubgroupSize <= 32 &&
             subgroup.maxSubgroupSize >= 32 && subgroup.maxComputeWorkgroupSubgroups >= groups &&
             (matrix_properties.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
             (subgroup.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
             limits.maxComputeWorkGroupInvocations >= 32u * groups &&
             limits.maxComputeWorkGroupSize[0] >= 32u * groups &&
             limits.maxComputeSharedMemorySize >= shared &&
             limits.maxStorageBufferRange >= fixture.input[0].size(),
         "limites Vulkan/SPAN incompatibles");
    check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr),
          "extensions Vulkan (taille)");
    std::vector<VkExtensionProperties> extensions(count);
    check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()),
          "extensions Vulkan");
    constexpr auto cooperative = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
    need(std::ranges::any_of(
             extensions,
             [](const auto& extension) { return std::string_view(extension.extensionName) == cooperative; }),
         cooperative);
    check_matrix(fixture.acc16);

    auto matrix = info<VkPhysicalDeviceCooperativeMatrixFeaturesKHR>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR);
    auto v13 = info<VkPhysicalDeviceVulkan13Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                                                      &matrix);
    auto v12 =
        info<VkPhysicalDeviceVulkan12Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13);
    auto v11 =
        info<VkPhysicalDeviceVulkan11Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12);
    auto features = info<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11);
    vkGetPhysicalDeviceFeatures2(physical, &features);
    need(matrix.cooperativeMatrix && v13.subgroupSizeControl && v13.computeFullSubgroups &&
             v13.synchronization2 && v12.shaderFloat16 && v12.vulkanMemoryModel &&
             v11.storageBuffer16BitAccess,
         "fonctionnalités Vulkan/SPAN incompatibles");
    matrix = info<VkPhysicalDeviceCooperativeMatrixFeaturesKHR>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR);
    matrix.cooperativeMatrix = VK_TRUE;
    v13 = info<VkPhysicalDeviceVulkan13Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                                                 &matrix);
    v13.subgroupSizeControl = v13.computeFullSubgroups = v13.synchronization2 = VK_TRUE;
    v12 = info<VkPhysicalDeviceVulkan12Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13);
    v12.shaderFloat16 = v12.vulkanMemoryModel = VK_TRUE;
    v11 = info<VkPhysicalDeviceVulkan11Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12);
    v11.storageBuffer16BitAccess = VK_TRUE;

    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
    const auto selected = std::ranges::find_if(
        families, [](const auto& f) { return f.queueCount && (f.queueFlags & VK_QUEUE_COMPUTE_BIT); });
    need(selected != families.end(), "aucune file compute");
    queue_family = static_cast<UInt>(selected - families.begin());
    constexpr float priority = 1.F;
    auto q = info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    q.queueFamilyIndex = queue_family;
    q.queueCount = 1;
    q.pQueuePriorities = &priority;
    auto d = info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &v11);
    d.queueCreateInfoCount = 1;
    d.pQueueCreateInfos = &q;
    d.enabledExtensionCount = 1;
    d.ppEnabledExtensionNames = &cooperative;
    check(vkCreateDevice(physical, &d, nullptr, &device), "vkCreateDevice");
    vkGetDeviceQueue(device, queue_family, 0, &queue);
    std::cout << "Appareil Vulkan vérifié : " << properties.properties.deviceName << '\n';
  }

  void check_matrix(bool acc16) const {
    auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    need(query != nullptr, "fonction des matrices KHR absente");
    UInt count = 0;
    check(query(physical, &count, nullptr), "matrices KHR (taille)");
    std::vector<VkCooperativeMatrixPropertiesKHR> matrices(
        count, info<VkCooperativeMatrixPropertiesKHR>(VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR));
    check(query(physical, &count, matrices.data()), "matrices KHR");
    const auto acc = acc16 ? VK_COMPONENT_TYPE_FLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT32_KHR;
    need(std::ranges::any_of(matrices,
                             [acc](const auto& m) {
                               return m.MSize == 16 && m.NSize == 16 && m.KSize == 16 &&
                                      m.scope == VK_SCOPE_SUBGROUP_KHR &&
                                      m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                      m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && m.CType == acc &&
                                      m.ResultType == acc && !m.saturatingAccumulation;
                             }),
         "matrice coopérative 16×16×16 absente");
  }

  std::array<VkDescriptorSet, 2> prepare_pipeline(const Fixture& fixture, bool banded) {
    std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
    for (UInt i = 0; i < bindings.size(); ++i)
      bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    auto layout = info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    layout.bindingCount = static_cast<UInt>(bindings.size());
    layout.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(device, &layout, nullptr, &descriptor_layout),
          "vkCreateDescriptorSetLayout");
    const auto push_bytes = static_cast<UInt>((banded ? 4U : 2U) * sizeof(UInt));
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    auto pl = info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &descriptor_layout;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &push;
    check(vkCreatePipelineLayout(device, &pl, nullptr, &pipeline_layout), "vkCreatePipelineLayout");
    auto module = info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    module.codeSize = fixture.shader.size() * sizeof(UInt);
    module.pCode = fixture.shader.data();
    check(vkCreateShaderModule(device, &module, nullptr, &shader), "vkCreateShaderModule");
    auto subgroup = info<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo>(
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO);
    subgroup.requiredSubgroupSize = 32;
    auto stage =
        info<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &subgroup);
    stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = shader;
    stage.pName = "main";
    auto p = info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
    p.stage = stage;
    p.layout = pipeline_layout;
    check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &p, nullptr, &pipeline),
          "vkCreateComputePipelines");

    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8};
    auto pool = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    pool.maxSets = 2;
    pool.poolSizeCount = 1;
    pool.pPoolSizes = &size;
    check(vkCreateDescriptorPool(device, &pool, nullptr, &descriptors), "vkCreateDescriptorPool");
    std::array<VkDescriptorSetLayout, 2> layouts{descriptor_layout, descriptor_layout};
    auto allocate = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    allocate.descriptorPool = descriptors;
    allocate.descriptorSetCount = 2;
    allocate.pSetLayouts = layouts.data();
    std::array<VkDescriptorSet, 2> result{};
    check(vkAllocateDescriptorSets(device, &allocate, result.data()), "vkAllocateDescriptorSets");
    return result;
  }

  void bind(VkDescriptorSet set, const std::array<Buffer, 3>& input, const Buffer& output) const {
    std::array<VkDescriptorBufferInfo, 4> resources{};
    std::array<VkWriteDescriptorSet, 4> writes{};
    for (UInt i = 0; i < writes.size(); ++i) {
      const auto& buffer = i < input.size() ? input[i] : output;
      resources[i] = {buffer.buffer, 0, buffer.size};
      writes[i] = info<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[i].dstSet = set;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &resources[i];
    }
    vkUpdateDescriptorSets(device, static_cast<UInt>(writes.size()), writes.data(), 0, nullptr);
  }

  void dispatch(const Fixture& fixture, const std::array<VkDescriptorSet, 2>& sets, bool banded) {
    auto pool = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    pool.queueFamilyIndex = queue_family;
    check(vkCreateCommandPool(device, &pool, nullptr, &commands), "vkCreateCommandPool");
    auto allocate = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    allocate.commandPool = commands;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    VkCommandBuffer command{};
    check(vkAllocateCommandBuffers(device, &allocate, &command), "vkAllocateCommandBuffers");
    auto begin = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(command, &begin), "vkBeginCommandBuffer");
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    const UInt width = fixture.shape[0];
    const UInt height = fixture.shape[1];
    for (std::size_t i = 0; i < sets.size(); ++i) {
      const auto set = sets[i];
      vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0,
                              nullptr);
      if (!banded) {
        vkCmdPushConstants(command, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fixture.shape),
                           fixture.shape.data());
        vkCmdDispatch(command, (width + 31) / 32, (height + 3) / 4, 1);
        continue;
      }
      const UInt split = i == 0 ? 1U : height - 1;
      const std::array cuts{0U, split, height};
      for (std::size_t edge = 1; edge < cuts.size(); ++edge) {
        const UInt first = cuts[edge - 1], end = cuts[edge];
        if (first == end) continue;
        if (edge > 1) {
          auto overlap = info<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
          overlap.srcStageMask = overlap.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
          overlap.srcAccessMask = overlap.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
          auto dependency = info<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
          dependency.memoryBarrierCount = 1;
          dependency.pMemoryBarriers = &overlap;
          vkCmdPipelineBarrier2(command, &dependency);
        }
        const std::array push{width, height, first, end};
        vkCmdPushConstants(command, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                           push.data());
        vkCmdDispatch(command, (width + 31) / 32, (end + 3) / 4 - first / 4, 1);
      }
    }
    auto memory = info<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
    memory.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    memory.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    memory.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    memory.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    auto dependency = info<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &memory;
    vkCmdPipelineBarrier2(command, &dependency);
    check(vkEndCommandBuffer(command), "vkEndCommandBuffer");
    auto fence_info = info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    check(vkCreateFence(device, &fence_info, nullptr, &fence), "vkCreateFence");
    auto submit = info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    check(vkQueueSubmit(queue, 1, &submit, fence), "vkQueueSubmit");
    const VkResult waited = vkWaitForFences(device, 1, &fence, VK_TRUE, 10'000'000'000ULL);
    if (waited != VK_SUCCESS) {
      std::cerr << "Attente Vulkan incomplète : " << waited << std::endl;
      std::quick_exit(2);  // Les allocations ne doivent pas être détruites si la file travaille encore.
    }
  }
};

void run(const Uuid& wanted, const Fixture& fixture, const Path& dump, bool banded) {
  need(!std::filesystem::exists(dump), "la sortie existe déjà");
  Context context;
  context.open(wanted, fixture);
  VkPhysicalDeviceMemoryProperties properties{};
  vkGetPhysicalDeviceMemoryProperties(context.physical, &properties);
  std::array<Buffer, 3> input;
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i].create(context.device, properties, fixture.input[i].size());
    std::memcpy(input[i].mapped, fixture.input[i].data(), fixture.input[i].size());
  }
  const std::size_t bytes = fixture.input[0].size();
  std::array<Buffer, 2> output;
  const auto sets = context.prepare_pipeline(fixture, banded);
  for (std::size_t i = 0; i < output.size(); ++i) {
    output[i].create(context.device, properties, bytes);
    std::memset(output[i].mapped, i == 0 ? 0xA5 : 0x5A, bytes);
    context.bind(sets[i], input, output[i]);
  }
  context.dispatch(fixture, sets, banded);
  need(std::memcmp(output[0].mapped, output[1].mapped, bytes) == 0, "sorties distinctes ou non initialisées");
  for (std::size_t i = 0; i < input.size(); ++i)
    need(std::memcmp(input[i].mapped, fixture.input[i].data(), fixture.input[i].size()) == 0,
         "entrée GPU modifiée");
  std::ofstream file(dump, std::ios::binary);
  file.write(static_cast<const char*>(output[0].mapped), static_cast<std::streamsize>(bytes));
  file.close();
  need(bool(file), "écriture incomplète");
  std::cout << bytes << " octets, deux sorties identiques\n";
}

}  // namespace

int main(int argc, char** argv) {
  static_assert(std::endian::native == std::endian::little);
  try {
    const std::span args(argv, static_cast<std::size_t>(argc));
    if (args.size() == 8 && std::string_view(args[1]) == "check") {
      const auto fixture = Fixture::load(args.subspan(2));
      std::cout << "Prévol CPU : Nhwc16 C" << fixture.channels << ", " << fixture.shape[0] << "×"
                << fixture.shape[1] << ", " << fixture.shader.size() * sizeof(UInt) << " octets SPIR-V\n";
      return 0;
    }
    if (args.size() == 10 &&
        (std::string_view(args[1]) == "run" || std::string_view(args[1]) == "run-bands")) {
      run(uuid(args[2]), Fixture::load(args.subspan(3, 6)), args[9],
          std::string_view(args[1]) == "run-bands");
      return 0;
    }
    std::cerr << "vertical_probe check W H C a16|a32 shader.spv dossier\n"
              << "vertical_probe run|run-bands UUID W H C a16|a32 shader.spv dossier sortie.f16\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
  }
  return 1;
}
