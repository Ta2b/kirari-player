#define main base_main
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

constexpr std::size_t kMaxBytes = 640U * 1024U * 1024U;
constexpr U kMaxTiles = 6;
constexpr U kMaxSamples = kMaxTiles * 16U * 8U;

struct Sample {
  U index;
  float reference, lower, upper;
};

struct Fixture {
  std::size_t input_elements{}, output_elements{}, weight_bytes{}, bias_bytes{};
  bool input_half{}, output_half{};
  U salt{};
  Tile grid{};
  std::vector<Tile> tiles;
  std::vector<Sample> samples;
  std::vector<U> guards;
  c64::Bytes weights, bias;
  std::vector<U> shader;

  std::size_t input_bytes() const { return input_elements * (input_half ? 2 : 4); }
  std::size_t output_bytes() const { return output_elements * (output_half ? 2 : 4); }

  static Fixture load(const path& folder, const path& spirv) {
    Fixture x;
    std::ifstream in(folder / "case.txt");
    std::string mark;
    U tiles = 0, samples = 0, guards = 0;
    require(bool(in >> mark >> x.input_elements >> x.output_elements >> x.weight_bytes >> x.bias_bytes >>
                 x.input_half >> x.output_half >> x.salt >> x.grid[0] >> x.grid[1] >> x.grid[2] >> tiles >>
                 samples >> guards) &&
                mark == "KIRARI_MLIR_PARITY_V1",
            "en-tête de fixture invalide");
    require(x.input_elements && x.output_elements && x.input_elements <= kMaxBytes / 2 &&
                x.output_elements <= kMaxBytes / 2 && x.weight_bytes &&
                x.weight_bytes <= 16U * 1024U * 1024U && x.bias_bytes <= 65536 &&
                x.input_bytes() + x.output_bytes() + x.weight_bytes + x.bias_bytes <= kMaxBytes,
            "bornes mémoire fixture invalides");
    require(tiles && tiles <= kMaxTiles && samples && samples <= kMaxSamples && guards && guards <= 1024,
            "bornes tuiles/échantillons invalides");
    std::set<Tile> unique_tiles;
    for (U i = 0; i < tiles; ++i) {
      Tile tile{};
      require(bool(in >> tile[0] >> tile[1] >> tile[2]) && tile[0] < x.grid[0] && tile[1] < x.grid[1] &&
                  tile[2] < x.grid[2] && unique_tiles.insert(tile).second,
              "tuile hors grille ou doublon");
      x.tiles.push_back(tile);
    }
    std::set<U> touched;
    for (U i = 0; i < samples; ++i) {
      Sample sample{};
      require(bool(in >> sample.index >> sample.reference >> sample.lower >> sample.upper) &&
                  sample.index < x.output_elements && touched.insert(sample.index).second &&
                  std::isfinite(sample.reference) && std::isfinite(sample.lower) &&
                  std::isfinite(sample.upper) && sample.lower <= sample.reference &&
                  sample.reference <= sample.upper,
              "échantillon hors sortie ou enveloppe invalide");
      x.samples.push_back(sample);
    }
    for (U i = 0; i < guards; ++i) {
      U guard;
      require(bool(in >> guard) && guard < x.output_elements && touched.insert(guard).second,
              "sentinelle invalide");
      x.guards.push_back(guard);
    }
    require(!(in >> mark), "données supplémentaires dans la fixture");
    require(fs::file_size(folder / "weights.bin") == x.weight_bytes, "taille des poids invalide");
    x.weights = c64::read(folder / "weights.bin");
    if (x.bias_bytes) {
      require(fs::file_size(folder / "bias.bin") == x.bias_bytes, "taille du biais invalide");
      x.bias = c64::read(folder / "bias.bin");
    }
    const auto code_bytes = fs::file_size(spirv);
    require(code_bytes >= 5 * sizeof(U) && code_bytes <= 65536 && code_bytes % sizeof(U) == 0,
            "taille SPIR-V");
    const auto code = c64::read(spirv);
    x.shader.resize(code_bytes / sizeof(U));
    std::memcpy(x.shader.data(), code.data(), code.size());
    require(x.shader[0] == 0x07230203, "en-tête SPIR-V");
    return x;
  }
};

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
      families, [](const auto& queue) { return (queue.queueFlags & VK_QUEUE_COMPUTE_BIT) && queue.timestampValidBits; });
  require(family != families.end(), "aucune file compute");
  gpu.family = static_cast<U>(family - families.begin());
  gpu.timestamp_bits = family->timestampValidBits;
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
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    for (type = 0; type < available.memoryTypeCount; ++type) {
      if ((req.memoryTypeBits & (1u << type)) &&
          (available.memoryTypes[type].propertyFlags & coherent) == coherent &&
          available.memoryHeaps[available.memoryTypes[type].heapIndex].size >= req.size)
        break;
    }
    require(type < available.memoryTypeCount, "mémoire SSBO locale, visible et cohérente absente");
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = req.size;
    allocation.memoryTypeIndex = type;
    ck(vkAllocateMemory(device, &allocation, nullptr, &memory));
    ck(vkBindBufferMemory(device, buffer, memory, 0));
    ck(vkMapMemory(device, memory, 0, size, 0, &mapped));
  }
};

U pattern(U i, U salt) {
  U x = i ^ salt;
  x = (x ^ (x >> 16)) * 0x7feb352du;
  x = (x ^ (x >> 15)) * 0x846ca68bu;
  return (x ^ (x >> 16)) & 63u;
}

float input_value(U code) {
  return static_cast<float>(static_cast<int>(code) - 31) / 32.F;
}

void fill_input(MappedBuffer& input, const Fixture& x) {
  if (x.input_half) {
    std::array<std::uint16_t, 64> half{};
    for (U i = 0; i < half.size(); ++i) half[i] = float_to_half(input_value(i));
    auto* data = static_cast<std::uint16_t*>(input.mapped);
    for (U i = 0; i < x.input_elements; ++i) data[i] = half[pattern(i, x.salt)];
  } else {
    auto* data = static_cast<float*>(input.mapped);
    for (U i = 0; i < x.input_elements; ++i) data[i] = input_value(pattern(i, x.salt));
  }
}

struct Pipeline {
  VkDevice device;
  VkDescriptorSetLayout descriptor_layout{};
  VkDescriptorPool descriptors{};
  VkPipelineLayout layout{};
  VkShaderModule shader{};
  VkPipeline compute{};
  VkCommandPool commands{};
  VkFence fence{};
  VkQueryPool timestamps{};
  VkCommandBuffer command{};

  ~Pipeline() {
    if (fence) vkDestroyFence(device, fence, nullptr);
    if (timestamps) vkDestroyQueryPool(device, timestamps, nullptr);
    if (commands) vkDestroyCommandPool(device, commands, nullptr);
    if (compute) vkDestroyPipeline(device, compute, nullptr);
    if (shader) vkDestroyShaderModule(device, shader, nullptr);
    if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
    if (descriptors) vkDestroyDescriptorPool(device, descriptors, nullptr);
    if (descriptor_layout) vkDestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
  }

  void prepare(const c64::Device& gpu, const Fixture& f, std::span<MappedBuffer* const> buffers, bool full = false) {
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
    ck(vkCreatePipelineLayout(device, &pl, nullptr, &layout));
    VkShaderModuleCreateInfo mod{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mod.codeSize = f.shader.size() * sizeof(U);
    mod.pCode = f.shader.data();
    ck(vkCreateShaderModule(device, &mod, nullptr, &shader));
    VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pc.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
    pc.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.stage.module = shader;
    pc.stage.pName = "conv";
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
    if (full) {
      VkQueryPoolCreateInfo query{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      query.queryType = VK_QUERY_TYPE_TIMESTAMP;
      query.queryCount = 2;
      ck(vkCreateQueryPool(device, &query, nullptr, &timestamps));
    }
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    ck(vkBeginCommandBuffer(command, &begin));
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, compute);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    if (full) {
      vkCmdResetQueryPool(command, timestamps, 0, 2);
      vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamps, 0);
      vkCmdDispatch(command, f.grid[0], f.grid[1], f.grid[2]);
      vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamps, 1);
    } else {
      for (const Tile& tile : f.tiles) vkCmdDispatchBase(command, tile[0], tile[1], tile[2], 1, 1, 1);
    }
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

U raw(const MappedBuffer& buffer, U index, bool half) {
  if (half) return static_cast<const std::uint16_t*>(buffer.mapped)[index];
  return std::bit_cast<U>(static_cast<const float*>(buffer.mapped)[index]);
}

void run(const Fixture& f, const Uuid& wanted) {
  c64::Device gpu;
  open(gpu, wanted, f.input_half || f.output_half);
  const auto& limits = gpu.props.limits;
  require(limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 16 &&
              limits.maxComputeWorkGroupSize[1] >= 8 && limits.maxPerStageDescriptorStorageBuffers >= 4 &&
              std::max({f.input_bytes(), f.output_bytes(), f.weight_bytes, f.bias_bytes}) <=
                  limits.maxStorageBufferRange,
          "limites de calcul/tampon insuffisantes");
  for (U axis = 0; axis < 3; ++axis)
    require(f.grid[axis] <= limits.maxComputeWorkGroupCount[axis], "limite de grille");
  MappedBuffer input(gpu.device), weights(gpu.device), bias(gpu.device), output(gpu.device);
  input.allocate(gpu, f.input_bytes());
  weights.allocate(gpu, f.weight_bytes);
  output.allocate(gpu, f.output_bytes());
  fill_input(input, f);
  std::memcpy(weights.mapped, f.weights.data(), f.weight_bytes);
  std::vector<MappedBuffer*> buffers{&input, &weights};
  if (f.bias_bytes) {
    bias.allocate(gpu, f.bias_bytes);
    std::memcpy(bias.mapped, f.bias.data(), f.bias_bytes);
    buffers.push_back(&bias);
  }
  buffers.push_back(&output);
  Pipeline pipeline{gpu.device};
  pipeline.prepare(gpu, f, buffers);
  std::vector<U> first(f.samples.size());
  float max_error = 0;
  for (U pass = 0; pass < 2; ++pass) {
    const U fill = pass == 0 ? 0xA5 : 0x5A;
    std::memset(output.mapped, static_cast<int>(fill), output.size);
    pipeline.submit(gpu.queue);
    for (std::size_t i = 0; i < f.samples.size(); ++i) {
      const auto& e = f.samples[i];
      const U bits = raw(output, e.index, f.output_half);
      const float value =
          f.output_half ? half_to_float(static_cast<std::uint16_t>(bits)) : std::bit_cast<float>(bits);
      if (!std::isfinite(value) || value < e.lower || value > e.upper || (pass != 0 && first[i] != bits)) {
        std::cerr << "sortie[" << e.index << "] = " << value << ", oracle=" << e.reference << ", intervalle=["
                  << e.lower << ',' << e.upper << "]\n";
        throw std::runtime_error("parité MLIR Vulkan refusée");
      }
      first[i] = bits;
      max_error = std::max(max_error, std::abs(value - e.reference));
    }
    const U sentinel = fill * (f.output_half ? 0x0101 : 0x01010101);
    for (U index : f.guards)
      require(raw(output, index, f.output_half) == sentinel, "écriture hors tuiles attendues");
  }
  require(std::memcmp(weights.mapped, f.weights.data(), f.weight_bytes) == 0 &&
              (!f.bias_bytes || std::memcmp(bias.mapped, f.bias.data(), f.bias_bytes) == 0),
          "constante GPU modifiée");
  std::cout << "{\"status\":\"gpu_pass\",\"samples\":" << f.samples.size() << ",\"tiles\":" << f.tiles.size()
            << ",\"guards\":" << f.guards.size() << ",\"max_abs_vs_cpu\":" << max_error << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  static_assert(std::endian::native == std::endian::little);
  try {
    if (argc == 4 && std::string_view(argv[1]) == "check") {
      const auto f = Fixture::load(argv[2], argv[3]);
      std::cout << "{\"status\":\"cpu_preflight_pass\",\"samples\":" << f.samples.size()
                << ",\"tiles\":" << f.tiles.size() << ",\"guards\":" << f.guards.size() << "}\n";
      return 0;
    }
    if (argc == 5 && std::string_view(argv[1]) == "run") {
      const Uuid wanted = parse_uuid(argv[2]);
      run(Fixture::load(argv[3], argv[4]), wanted);
      return 0;
    }
    std::cerr << "probe check DOSSIER SHADER.spv\nprobe run UUID DOSSIER SHADER.spv\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
  }
  return 1;
}

#undef main
#include <array>
#include <cstdint>
#include <cstring>

namespace {

constexpr Tile kScalarGrid{60, 68, 64};
constexpr Tile kTiledGrid{15, 68, 32};

double elapsed(const c64::Device& gpu, const Pipeline& pipeline) {
  std::array<std::uint64_t, 2> raw{};
  ck(vkGetQueryPoolResults(gpu.device, pipeline.timestamps, 0, static_cast<U>(raw.size()), sizeof(raw), raw.data(),
                           sizeof(raw[0]), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  const auto mask =
      gpu.timestamp_bits < 64 ? (std::uint64_t{1} << gpu.timestamp_bits) - 1 : ~std::uint64_t{0};
  const auto ticks = (raw[1] - raw[0]) & mask;
  require(ticks > 0 && gpu.props.limits.timestampPeriod > 0, "horodatage Vulkan vide");
  return static_cast<double>(ticks) * static_cast<double>(gpu.props.limits.timestampPeriod) / 1e6;
}

U repetitions(std::string_view text) {
  U count = 0;
  auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), count);
  require(error == std::errc{} && end == text.data() + text.size() && count >= 2 && count <= 20,
          "nombre de cycles ABBA attendu de 2 à 20");
  return count;
}

void emit_timing(std::string_view name, const std::vector<double>& values) {
  std::vector sorted(values);
  std::ranges::sort(sorted);
  const auto p50 = (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]) * 0.5;
  const auto p95 = sorted[(95U * sorted.size() + 99U) / 100U - 1U];
  std::cout << ",\"" << name << "\":{\"p50_ms\":" << p50 << ",\"p95_ms\":" << p95 << ",\"values_ms\":[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << values[i];
  }
  std::cout << "]}";
}

void compare_shaders(Fixture a, Fixture b, const Uuid& wanted, U cycles) {
  require(a.grid == kScalarGrid && b.grid == kScalarGrid && a.input_half && a.output_half &&
              a.input_elements == 64U * 540U * 960U && a.output_elements == a.input_elements &&
              a.weights == b.weights && a.bias == b.bias && a.salt == b.salt,
          "contrat FP16 de la convolution C64");
  b.grid = kTiledGrid;
  c64::Device gpu;
  open(gpu, wanted, true);
  const auto& limits = gpu.props.limits;
  require(limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 16 &&
              limits.maxComputeWorkGroupSize[1] >= 8 && limits.maxPerStageDescriptorStorageBuffers >= 4 &&
              std::max({a.input_bytes(), a.output_bytes(), a.weight_bytes, a.bias_bytes}) <=
                  limits.maxStorageBufferRange,
          "limites de calcul/tampon insuffisantes");
  for (U axis = 0; axis < 3; ++axis)
    require(a.grid[axis] <= limits.maxComputeWorkGroupCount[axis], "limite de grille");

  MappedBuffer input(gpu.device), weights(gpu.device), bias(gpu.device), output(gpu.device);
  input.allocate(gpu, a.input_bytes());
  weights.allocate(gpu, a.weight_bytes);
  bias.allocate(gpu, a.bias_bytes);
  output.allocate(gpu, a.output_bytes());
  fill_input(input, a);
  std::memcpy(weights.mapped, a.weights.data(), a.weight_bytes);
  std::memcpy(bias.mapped, a.bias.data(), a.bias_bytes);
  const std::array<MappedBuffer*, 4> buffers{&input, &weights, &bias, &output};
  Pipeline scalar{gpu.device}, tiled{gpu.device};
  scalar.prepare(gpu, a, buffers, true);
  tiled.prepare(gpu, b, buffers, true);

  std::memset(output.mapped, 0xa5, output.size);
  scalar.submit(gpu.queue);
  const auto* memory = static_cast<const std::uint16_t*>(output.mapped);
  const std::span values(memory, a.output_elements);
  const std::vector<std::uint16_t> reference(values.begin(), values.end());
  std::memset(output.mapped, 0x5a, output.size);
  tiled.submit(gpu.queue);
  std::size_t errors = 0, nonfinite = 0;
  float max_abs = 0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto av = reference[i], bv = values[i];
    const float x = half_to_float(av), y = half_to_float(bv);
    errors += av != bv;
    nonfinite += !std::isfinite(x) || !std::isfinite(y);
    max_abs = std::max(max_abs, std::abs(x - y));
  }
  for (const auto& sample : a.samples) {
    const float x = half_to_float(reference[sample.index]);
    const float y = half_to_float(values[sample.index]);
    require(x >= sample.lower && x <= sample.upper && y >= sample.lower && y <= sample.upper,
            "sortie hors enveloppe de l'oracle CPU");
  }
  std::cout << "{\"status\":\"" << (errors || nonfinite ? "parity_refused" : "pass")
            << "\",\"outputs\":" << values.size() << ",\"different_bits\":" << errors
            << ",\"nonfinite\":" << nonfinite << ",\"max_abs_error\":" << max_abs
            << ",\"oracle_samples\":" << a.samples.size() << ",\"abba_cycles\":" << cycles;
  if (errors || nonfinite) {
    std::cout << "}\n";
    throw std::runtime_error("parité exacte requise avant chronométrage");
  }
  std::vector<double> scalar_ms, tiled_ms;
  for (U i = 0; i < cycles; ++i) {
    for (const Pipeline* arm : {&scalar, &tiled, &tiled, &scalar}) {
      arm->submit(gpu.queue);
      auto& samples = arm == &scalar ? scalar_ms : tiled_ms;
      samples.push_back(elapsed(gpu, *arm));
    }
  }
  require(std::memcmp(weights.mapped, a.weights.data(), a.weight_bytes) == 0 &&
              std::memcmp(bias.mapped, a.bias.data(), a.bias_bytes) == 0, "poids/biais du GPU modifiés");
  emit_timing("ordered_scalar", scalar_ms);
  emit_timing("tiled", tiled_ms);
  std::cout << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 7 && std::string_view(argv[1]) == "pair") {
      const auto wanted = parse_uuid(argv[2]);
      compare_shaders(Fixture::load(argv[3], argv[4]), Fixture::load(argv[3], argv[5]), wanted,
                      repetitions(argv[6]));
      return 0;
    }
    return base_main(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
