// Parité portée de tuiles NCHW dans les vrais shaders MLIR à forme fixe.
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <set>

#include "gpu/slang/vulkan.h"
#include "kernels/ref/half.h"

namespace {

using c64::ck;
using c64::require;
using c64::U;
namespace fs = c64::fs;
using fs::path;
using kirari::kernels::ref::float_to_half;
using kirari::kernels::ref::half_to_float;
using Tile = std::array<U, 3>;
using Uuid = std::array<std::uint8_t, VK_UUID_SIZE>;

Uuid parse_uuid(std::string_view text) {
  Uuid bytes{};
  require(text.size() == bytes.size() * 2, "UUID Vulkan en 32 caractères hexadécimaux requis");
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    U value = 0;
    const char* first = text.data() + i * 2;
    auto [end, error] = std::from_chars(first, first + 2, value, 16);
    require(error == std::errc{} && end == first + 2, "UUID Vulkan invalide");
    bytes[i] = static_cast<std::uint8_t>(value);
  }
  return bytes;
}

void open(c64::Device& gpu, const Uuid& uuid, bool half) {
  VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  application.apiVersion = VK_API_VERSION_1_3;
  application.pApplicationName = "Kirari MLIR conv parity";
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ci.pApplicationInfo = &application;
  ck(vkCreateInstance(&ci, nullptr, &gpu.instance));
  U count = 0;
  ck(vkEnumeratePhysicalDevices(gpu.instance, &count, nullptr));
  require(count, "aucun appareil Vulkan");
  std::vector<VkPhysicalDevice> devices(count);
  ck(vkEnumeratePhysicalDevices(gpu.instance, &count, devices.data()));
  for (const auto dev : devices) {
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    vkGetPhysicalDeviceProperties2(dev, &properties);
    if (std::ranges::equal(id.deviceUUID, uuid)) {
      gpu.physical = dev;
      gpu.props = properties.properties;
      break;
    }
  }
  require(gpu.physical && gpu.props.apiVersion >= VK_API_VERSION_1_3,
          "UUID absent ou Vulkan 1.3 indisponible");
  vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical, &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical, &count, families.data());
  const auto family = std::ranges::find_if(
      families, [](const auto& queue) { return queue.queueFlags & VK_QUEUE_COMPUTE_BIT; });
  require(family != families.end(), "aucune file compute");
  gpu.family = static_cast<U>(family - families.begin());
  VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
  VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
  vkGetPhysicalDeviceFeatures2(gpu.physical, &features);
  require(!half || (v11.storageBuffer16BitAccess && v12.shaderFloat16), "SSBO/arithmétique FP16 absents");
  v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  v11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
  v11.storageBuffer16BitAccess = v12.shaderFloat16 = half;
  constexpr float priority = 1.F;
  VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  q.queueFamilyIndex = gpu.family;
  q.queueCount = 1;
  q.pQueuePriorities = &priority;
  VkDeviceCreateInfo device{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  device.queueCreateInfoCount = 1;
  device.pQueueCreateInfos = &q;
  device.pNext = &v11;
  ck(vkCreateDevice(gpu.physical, &device, nullptr, &gpu.device));
  vkGetDeviceQueue(gpu.device, gpu.family, 0, &gpu.queue);
}

struct MappedBuffer : c64::Buffer {
  void* mapped{};
  std::size_t size{};
  explicit MappedBuffer(VkDevice device) : c64::Buffer(device) {}
  MappedBuffer(const MappedBuffer&) = delete;
  MappedBuffer& operator=(const MappedBuffer&) = delete;
  ~MappedBuffer() {
    if (mapped) vkUnmapMemory(device, memory);
  }

  void allocate(const c64::Device& gpu, std::size_t bytes) {
    size = bytes;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ck(vkCreateBuffer(device, &info, nullptr, &buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, buffer, &req);
    VkPhysicalDeviceMemoryProperties available{};
    vkGetPhysicalDeviceMemoryProperties(gpu.physical, &available);
    constexpr VkMemoryPropertyFlags coherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (type = 0; type < available.memoryTypeCount; ++type) {
      if ((req.memoryTypeBits & (1u << type)) &&
          (available.memoryTypes[type].propertyFlags & coherent) == coherent &&
          available.memoryHeaps[available.memoryTypes[type].heapIndex].size >= req.size)
        break;
    }
    require(type < available.memoryTypeCount, "mémoire SSBO visible cohérente absente");
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = req.size;
    allocation.memoryTypeIndex = type;
    ck(vkAllocateMemory(device, &allocation, nullptr, &memory));
    ck(vkBindBufferMemory(device, buffer, memory, 0));
    ck(vkMapMemory(device, memory, 0, size, 0, &mapped));
  }
};

struct Push { U channels, spatial; float epsilon; };
static_assert(sizeof(Push) == 12);
struct Pipeline {
  VkDevice device;
  VkDescriptorSetLayout descriptor_layout{};
  VkDescriptorPool descriptors{};
  VkPipelineLayout layout{};
  VkShaderModule shader{};
  VkPipeline compute{};
  VkCommandPool commands{};
  VkFence fence{};
  VkCommandBuffer command{};

  ~Pipeline() {
    if (fence) vkDestroyFence(device, fence, nullptr);
    if (commands) vkDestroyCommandPool(device, commands, nullptr);
    if (compute) vkDestroyPipeline(device, compute, nullptr);
    if (shader) vkDestroyShaderModule(device, shader, nullptr);
    if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
    if (descriptors) vkDestroyDescriptorPool(device, descriptors, nullptr);
    if (descriptor_layout) vkDestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
  }

  void prepare(const c64::Device& gpu, const std::vector<U>& shader_words, std::span<MappedBuffer* const> buffers, const Push& push, U batch) {
    std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
    const U count = static_cast<U>(buffers.size());
    for (U i = 0; i < count; ++i)
      bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount = count;
    dl.pBindings = bindings.data();
    ck(vkCreateDescriptorSetLayout(device, &dl, nullptr, &descriptor_layout));
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &descriptor_layout;
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &range;
    ck(vkCreatePipelineLayout(device, &pl, nullptr, &layout));
    VkShaderModuleCreateInfo mod{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mod.codeSize = shader_words.size() * sizeof(U);
    mod.pCode = shader_words.data();
    ck(vkCreateShaderModule(device, &mod, nullptr, &shader));
    VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pc.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
    pc.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.stage.module = shader;
    pc.stage.pName = "main";
    pc.layout = layout;
    ck(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pc, nullptr, &compute));
    const VkDescriptorPoolSize kind{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, count};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 1;
    pool.poolSizeCount = 1;
    pool.pPoolSizes = &kind;
    ck(vkCreateDescriptorPool(device, &pool, nullptr, &descriptors));
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = descriptors;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &descriptor_layout;
    VkDescriptorSet set{};
    ck(vkAllocateDescriptorSets(device, &alloc, &set));
    std::array<VkDescriptorBufferInfo, 4> infos{};
    std::array<VkWriteDescriptorSet, 4> writes{};
    for (U i = 0; i < count; ++i) {
      infos[i] = {buffers[i]->buffer, 0, buffers[i]->size};
      writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      writes[i].dstSet = set;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device, count, writes.data(), 0, nullptr);
    VkCommandPoolCreateInfo command_pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    command_pool.queueFamilyIndex = gpu.family;
    ck(vkCreateCommandPool(device, &command_pool, nullptr, &commands));
    VkCommandBufferAllocateInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cb.commandPool = commands;
    cb.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb.commandBufferCount = 1;
    ck(vkAllocateCommandBuffers(device, &cb, &command));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    ck(vkBeginCommandBuffer(command, &begin));
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, compute);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &push);
    vkCmdDispatch(command, push.channels, batch, 1);
    c64::barrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    ck(vkEndCommandBuffer(command));
    const VkFenceCreateInfo fence_ci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    ck(vkCreateFence(device, &fence_ci, nullptr, &fence));
  }

  void submit(VkQueue queue) const {
    ck(vkResetFences(device, 1, &fence));
    VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    s.commandBufferCount = 1;
    s.pCommandBuffers = &command;
    ck(vkQueueSubmit(queue, 1, &s, fence));
    const auto result = vkWaitForFences(device, 1, &fence, VK_TRUE, 5'000'000'000ULL);
    if (result != VK_SUCCESS) {
      std::cerr << "Attente Vulkan incomplète : " << result << std::endl;
      std::quick_exit(2);
    }
  }
};

}  // namespace
namespace {

constexpr U kBatch = 2;
constexpr U kChannels = 3;
constexpr float kEpsilon = 1e-5F;
constexpr std::array<U, 4> kPlanes{129, 8640, 34560, 138240};
constexpr std::array<float, 3> kScale{1.F, -0.75F, 1.25F};
constexpr std::array<float, 3> kBias{0.25F, 0.F, -0.25F};

std::vector<U> load_shader(const path& shader) {
  const auto code = c64::read(shader);
  require(code.size() >= 5 * sizeof(U) && code.size() <= 65536 && code.size() % sizeof(U) == 0,
          "taille SPIR-V de la sonde");
  std::vector<U> result(code.size() / sizeof(U));
  std::memcpy(result.data(), code.data(), code.size());
  require(result[0] == 0x07230203, "en-tête SPIR-V");
  return result;
}

float input_value(U batch, U channel, U pixel, U plane) {
  if (channel == 0) return batch == 0 ? 4096.F : -2048.F;
  if (channel == 1) return batch == 0 ? 4096.F + (pixel % 3 == 0 ? 4.F : 0.F)
                                       : 0.5F + (pixel % 7 == 0 ? 0x1p-11F : 0.F);
  if (batch == 1) return -2048.F + (pixel == plane - 1 ? 1.F : 0.F);
  return static_cast<float>(static_cast<int>(pixel % 37) - 18) * 0.25F;
}

int fp16_order(std::uint16_t bits) {
  const int magnitude = bits & 0x7fff;
  return (bits & 0x8000) ? -magnitude : magnitude;
}

std::pair<U, std::size_t> verify(const c64::Device& gpu, const std::vector<U>& shader, U pixels) {
  const Push push{kChannels, pixels, kEpsilon};
  const auto elements = static_cast<std::size_t>(kBatch) * kChannels * pixels;
  const auto bytes = elements * sizeof(std::uint16_t);
  auto run = [&](MappedBuffer& buf, std::span<const float> source) {
    buf.allocate(gpu, source.size() * sizeof(std::uint16_t));
    std::ranges::transform(source, static_cast<std::uint16_t*>(buf.mapped), float_to_half);
  };
  MappedBuffer input(gpu.device), scale(gpu.device), bias(gpu.device), output(gpu.device);
  input.allocate(gpu, bytes);
  run(scale, kScale);
  run(bias, kBias);
  output.allocate(gpu, bytes);
  auto* x = static_cast<std::uint16_t*>(input.mapped);
  auto* y = static_cast<std::uint16_t*>(output.mapped);
  std::vector<std::uint16_t> witness(elements);
  for (U n = 0; n < kBatch; ++n) {
    for (U c = 0; c < kChannels; ++c) {
      const auto base = static_cast<std::size_t>(n * kChannels + c) * pixels;
      for (U i = 0; i < pixels; ++i) x[base + i] = float_to_half(input_value(n, c, i, pixels));
      double mean = 0, variance = 0;
      for (U i = 0; i < pixels; ++i) mean += half_to_float(x[base + i]);
      mean /= pixels;
      for (U i = 0; i < pixels; ++i) {
        const double delta = half_to_float(x[base + i]) - mean;
        variance += delta * delta;
      }
      variance /= pixels;
      const double denom = std::sqrt(variance + kEpsilon);
      for (U i = 0; i < pixels; ++i) {
        const double value = kScale[c] * (half_to_float(x[base + i]) - mean) / denom + kBias[c];
        witness[base + i] = float_to_half(static_cast<float>(value));
      }
    }
  }
  const std::array<MappedBuffer*, 4> buffers{&input, &scale, &bias, &output};
  Pipeline pipeline{gpu.device};
  pipeline.prepare(gpu, shader, buffers, push, kBatch);
  std::vector<std::uint16_t> first;
  U maximum = 0;
  std::size_t differences = 0;
  for (int pattern : {0xa5, 0x5a}) {
    std::memset(y, pattern, bytes);
    pipeline.submit(gpu.queue);
    if (first.empty()) first.assign(y, y + elements);
    else require(first == std::vector<std::uint16_t>(y, y + elements), "rejeu non déterministe");
    for (std::size_t i = 0; i < elements; ++i) {
      require(std::isfinite(half_to_float(y[i])), "résultat GPU non fini");
      const auto distance = static_cast<U>(std::abs(fp16_order(y[i]) - fp16_order(witness[i])));
      maximum = std::max(maximum, distance);
      if (pattern == 0xa5) differences += distance != 0;
    }
  }
  require(maximum <= 1, "oracle FP64 hors de la borne locale 1 ULP FP16");
  return {maximum, differences};
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--check") {
      const auto shader = load_shader(argv[2]);
      std::cout << "{\"status\":\"cpu_preflight_pass\",\"words\":" << shader.size() << "}\n";
      return 0;
    }
    require(argc == 4 && std::string_view(argv[1]) == "--run-local-authorized",
            "--run-local-authorized UUID SHADER.spv");
    const auto shader = load_shader(argv[3]);
    c64::Device gpu;
    open(gpu, parse_uuid(argv[2]), true);
    for (U pixels : kPlanes) {
      auto [ulps, changes] = verify(gpu, shader, pixels);
      std::cout << "{\"status\":\"gpu_pass\",\"spatial\":" << pixels << ",\"max_ulp16\":" << ulps
                << ",\"different_outputs\":" << changes << "}\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
