#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <vulkan/vulkan.hpp>

#include "kernels/ref/gmfss.h"

namespace {

namespace gm = kirari::kernels;
namespace ref = kirari::kernels::ref;

static_assert(sizeof(_Float16) == sizeof(std::uint16_t));
static_assert(gm::kGmfssMetricLimit == 10.0F && gm::kGmfssNormalizeEpsilon == 1e-7F);

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::uint16_t half(float value) {
  return std::bit_cast<std::uint16_t>(static_cast<_Float16>(value));
}

float widen(std::uint16_t value) {
  return static_cast<float>(std::bit_cast<_Float16>(value));
}

struct Shape {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t channels;

  std::uint32_t plane() const { return width * height; }
  std::uint32_t groups() const { return (plane() + 63) / 64; }
};

struct Job {
  Shape shape;
  std::vector<std::uint16_t> source = std::vector<std::uint16_t>(shape.channels * shape.plane());
  std::vector<float> flow = std::vector<float>(2 * shape.plane());
  std::vector<std::uint16_t> metric = std::vector<std::uint16_t>(shape.plane());
  float side_time = 1.0F;
  bool coverage = true;

  std::vector<float> oracle() const {
    gm::PlaneF plane(static_cast<int>(shape.width), static_cast<int>(shape.height));
    std::vector<gm::PlaneF> input(shape.channels, plane);
    ref::SplatMotion motion{{plane, plane, plane}};
    for (std::uint32_t channel = 0; channel < shape.channels; ++channel) {
      auto values = std::span(source).subspan(channel * shape.plane(), shape.plane());
      std::ranges::transform(values, input[channel].data.begin(), widen);
    }
    std::copy_n(flow.begin(), shape.plane(), motion.planes[0].data.begin());
    std::copy_n(flow.begin() + shape.plane(), shape.plane(), motion.planes[1].data.begin());
    std::ranges::transform(metric, motion.planes[2].data.begin(), widen);
    auto result = ref::soft_splat_at(input, motion, side_time, gm::MotionGrid{});
    require(result.has_value(), "échec de l’oracle Kirari");
    std::vector<float> flat;
    for (const gm::PlaneF& p : result->planes) flat.insert(flat.end(), p.data.begin(), p.data.end());
    if (coverage) flat.insert(flat.end(), result->coverage.data.begin(), result->coverage.data.end());
    return flat;
  }
};

Job border_job() {
  Job job{{31, 9, 2}};
  const auto plane = job.shape.plane();
  const auto edge = job.shape.width * 3;
  std::fill_n(job.flow.begin(), plane, 64.0F);
  for (std::uint32_t i = 0; i < plane; ++i) {
    job.source[i] = half(static_cast<float>(i % 7 + 1) / 8.0F);
    job.source[plane + i] = half(0.5F);
    job.metric[i] = half(static_cast<float>(static_cast<int>(i % 5) - 2) / 8.0F);
  }
  job.source[edge] = half(1.0F);
  job.flow[edge] = -0.9999F;
  job.flow[edge + 4] = 0.5F;
  job.flow[edge + 5] = -0.5F;
  job.flow[edge + 6] = std::numeric_limits<float>::quiet_NaN();
  job.flow[edge + 7] = std::numeric_limits<float>::infinity();
  job.flow[plane + edge + 4] = 0.5F;
  job.flow[plane + edge + 5] = 0.5F;
  return job;
}

Job weighted_job(std::uint32_t channels, int side, bool coverage) {
  Job job{{17, 7, channels}};
  job.side_time = gm::gmfss_side_time(side, 0.25F);
  job.coverage = coverage;
  const auto plane = job.shape.plane();
  for (std::uint32_t i = 0; i < plane; ++i) {
    const float x = static_cast<float>(i % job.shape.width);
    const float y = static_cast<float>(i / job.shape.width);
    // Pour le côté à s = 0,75, beaucoup de pixels arrivent sur les mêmes destinations.
    job.flow[i] = (6.25F - x) * 1.25F;
    job.flow[plane + i] = (2.5F - y) * 1.25F;
    job.metric[i] = half(static_cast<float>(static_cast<int>(i % 27) - 13));
    for (std::uint32_t c = 0; c < channels; ++c)
      job.source[c * plane + i] = half(static_cast<float>(static_cast<int>((c * 7 + i) % 31) - 15) / 16.0F);
  }
  job.metric[0] = half(std::numeric_limits<float>::quiet_NaN());
  job.metric[1] = half(std::numeric_limits<float>::infinity());
  job.metric[2] = half(-std::numeric_limits<float>::infinity());
  return job;
}

struct Buffer {
  vk::UniqueDeviceMemory memory;
  vk::UniqueBuffer buffer;
  vk::DeviceSize size;
};

struct Pipeline {
  vk::UniqueDescriptorSetLayout descriptors;
  vk::UniquePipelineLayout layout;
  vk::UniquePipeline pipeline;
};

Pipeline load_pipeline(vk::Device device, const char* path, std::uint32_t bindings,
                       std::uint32_t push_bytes) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  require(file.good(), "module SPIR-V illisible");
  const auto length = static_cast<std::size_t>(file.tellg());
  require(length != 0 && length % sizeof(std::uint32_t) == 0, "taille SPIR-V invalide");
  std::vector<std::uint32_t> words(length / sizeof(std::uint32_t));
  file.seekg(0);
  require(static_cast<bool>(
              file.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(length))),
          "lecture SPIR-V incomplète");
  const auto module = device.createShaderModuleUnique(vk::ShaderModuleCreateInfo({}, length, words.data()));
  std::vector<vk::DescriptorSetLayoutBinding> descriptors;
  for (std::uint32_t i = 0; i < bindings; ++i)
    descriptors.emplace_back(i, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute);
  auto set_layout =
      device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo({}, descriptors));
  const vk::PushConstantRange range(vk::ShaderStageFlagBits::eCompute, 0, push_bytes);
  auto layout = device.createPipelineLayoutUnique(vk::PipelineLayoutCreateInfo({}, *set_layout, range));
  const vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, *module, "main");
  auto pipeline = device.createComputePipelineUnique({}, vk::ComputePipelineCreateInfo({}, stage, *layout));
  return {std::move(set_layout), std::move(layout), std::move(pipeline.value)};
}

void dispatch(vk::CommandBuffer commands, const Pipeline& pipeline, vk::DescriptorSet set,
              std::span<const std::uint32_t> push, std::uint32_t x, std::uint32_t y) {
  commands.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline.pipeline);
  commands.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipeline.layout, 0, set, {});
  commands.pushConstants(*pipeline.layout, vk::ShaderStageFlagBits::eCompute, 0,
                         static_cast<std::uint32_t>(push.size_bytes()), push.data());
  commands.dispatch(x, y, 1);
}

class SoftwareVulkan {
 public:
  SoftwareVulkan(const char* accumulate, const char* normalize) {
    const vk::ApplicationInfo app("Kirari GMFSS probe", 1, nullptr, 0, VK_API_VERSION_1_2);
    instance_ = vk::createInstanceUnique(vk::InstanceCreateInfo({}, &app));
    for (const vk::PhysicalDevice candidate : instance_->enumeratePhysicalDevices()) {
      if (candidate.getProperties().deviceType == vk::PhysicalDeviceType::eCpu) {
        physical_ = candidate;
        break;
      }
    }
    require(static_cast<bool>(physical_), "aucun appareil Vulkan logiciel CPU");
    const auto properties = physical_.getProperties();
    require(properties.apiVersion >= VK_API_VERSION_1_2, "Vulkan 1.2 nécessaire");
    const auto queues = physical_.getQueueFamilyProperties();
    const auto found = std::ranges::find_if(queues, [](const vk::QueueFamilyProperties& q) {
      return q.queueCount && (q.queueFlags & vk::QueueFlagBits::eCompute);
    });
    require(found != queues.end(), "aucune file compute");
    queue_family_ = static_cast<std::uint32_t>(found - queues.begin());
    const auto features =
        physical_.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDevice16BitStorageFeatures>();
    require(features.get<vk::PhysicalDevice16BitStorageFeatures>().storageBuffer16BitAccess,
            "storageBuffer16BitAccess indisponible");
    vk::PhysicalDevice16BitStorageFeatures storage;
    storage.storageBuffer16BitAccess = true;
    const float priority = 1.0F;
    const vk::DeviceQueueCreateInfo queue({}, queue_family_, 1, &priority);
    vk::DeviceCreateInfo device({}, queue);
    device.pNext = &storage;
    device_ = physical_.createDeviceUnique(device);
    queue_ = device_->getQueue(queue_family_, 0);
    accumulate_ = load_pipeline(*device_, accumulate, 4, 16);
    normalize_ = load_pipeline(*device_, normalize, 2, 12);
    std::printf("Vulkan CPU : %s\n", properties.deviceName.data());
  }

  std::vector<std::uint16_t> splat(const Job& job) const {
    const auto [width, height, channels] = job.shape;
    const auto plane = job.shape.plane();
    const std::uint32_t coverage = job.coverage ? 1 : 0;
    const Buffer source = upload(std::span<const std::uint16_t>(job.source));
    const Buffer flow = upload(std::span<const float>(job.flow));
    const Buffer metric = upload(std::span<const std::uint16_t>(job.metric));
    const Buffer sums =
        make_buffer(sizeof(std::uint32_t) * (channels + 1) * plane, vk::BufferUsageFlagBits::eTransferDst);
    std::vector<std::uint16_t> pixels((channels + coverage) * plane);
    const Buffer output = make_buffer(sizeof(std::uint16_t) * pixels.size());

    const vk::DescriptorPoolSize descriptors(vk::DescriptorType::eStorageBuffer, 6);
    const auto pool = device_->createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo({}, 2, descriptors));
    const std::array layouts{*accumulate_.descriptors, *normalize_.descriptors};
    const auto sets = device_->allocateDescriptorSets(vk::DescriptorSetAllocateInfo(*pool, layouts));
    bind(sets[0], {&source, &flow, &metric, &sums});
    bind(sets[1], {&sums, &output});

    const auto command_pool = device_->createCommandPoolUnique(vk::CommandPoolCreateInfo({}, queue_family_));
    const auto commands = device_
                              ->allocateCommandBuffers(vk::CommandBufferAllocateInfo(
                                  *command_pool, vk::CommandBufferLevel::ePrimary, 1))
                              .front();
    commands.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
    commands.fillBuffer(*sums.buffer, 0, sums.size, 0);
    barrier(commands, sums, vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eTransferWrite,
            vk::PipelineStageFlagBits::eComputeShader,
            vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
    const std::array accumulate_push{width, height, channels, std::bit_cast<std::uint32_t>(job.side_time)};
    dispatch(commands, accumulate_, sets[0], accumulate_push, job.shape.groups(), 1);
    barrier(commands, sums, vk::PipelineStageFlagBits::eComputeShader, vk::AccessFlagBits::eShaderWrite,
            vk::PipelineStageFlagBits::eComputeShader, vk::AccessFlagBits::eShaderRead);
    const std::array normalize_push{plane, channels, coverage};
    dispatch(commands, normalize_, sets[1], normalize_push, job.shape.groups(), channels + coverage);
    barrier(commands, output, vk::PipelineStageFlagBits::eComputeShader, vk::AccessFlagBits::eShaderWrite,
            vk::PipelineStageFlagBits::eHost, vk::AccessFlagBits::eHostRead);
    commands.end();

    const auto fence = device_->createFenceUnique({});
    vk::SubmitInfo submit({}, {}, commands);
    queue_.submit(submit, *fence);
    VkFence fence_handle = static_cast<VkFence>(*fence);
    require(
        vkWaitForFences(static_cast<VkDevice>(*device_), 1, &fence_handle, VK_TRUE, UINT64_MAX) == VK_SUCCESS,
        "échec de la sonde en file Vulkan");
    void* mapping = device_->mapMemory(*output.memory, 0, output.size);
    std::memcpy(pixels.data(), mapping, pixels.size() * sizeof(std::uint16_t));
    device_->unmapMemory(*output.memory);
    return pixels;
  }

 private:
  Buffer make_buffer(vk::DeviceSize size, vk::BufferUsageFlags usage = {}) const {
    auto buffer = device_->createBufferUnique(
        vk::BufferCreateInfo({}, size, vk::BufferUsageFlagBits::eStorageBuffer | usage));
    const auto extent = device_->getBufferMemoryRequirements(*buffer);
    const auto memory_types = physical_.getMemoryProperties();
    const auto wanted = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
    for (std::uint32_t i = 0; i < memory_types.memoryTypeCount; ++i) {
      if ((extent.memoryTypeBits & (1u << i)) &&
          (memory_types.memoryTypes[i].propertyFlags & wanted) == wanted) {
        auto memory = device_->allocateMemoryUnique(vk::MemoryAllocateInfo(extent.size, i));
        device_->bindBufferMemory(*buffer, *memory, 0);
        return {std::move(memory), std::move(buffer), size};
      }
    }
    throw std::runtime_error("aucun type de mémoire hôte cohérente");
  }

  template <typename T>
  Buffer upload(std::span<const T> data) const {
    auto buffer = make_buffer(data.size_bytes());
    void* mapping = device_->mapMemory(*buffer.memory, 0, buffer.size);
    std::memcpy(mapping, data.data(), data.size_bytes());
    device_->unmapMemory(*buffer.memory);
    return buffer;
  }

  void bind(vk::DescriptorSet descriptors, std::initializer_list<const Buffer*> buffers) const {
    std::vector<vk::DescriptorBufferInfo> infos;
    for (const Buffer* b : buffers) infos.emplace_back(*b->buffer, 0, b->size);
    std::vector<vk::WriteDescriptorSet> writes;
    for (std::uint32_t i = 0; i < infos.size(); ++i)
      writes.emplace_back(descriptors, i, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &infos[i]);
    device_->updateDescriptorSets(writes, {});
  }

  static void barrier(vk::CommandBuffer commands, const Buffer& buffer, vk::PipelineStageFlags source_stage,
                      vk::AccessFlags source_access, vk::PipelineStageFlags target_stage,
                      vk::AccessFlags target_access) {
    const vk::BufferMemoryBarrier dependency(source_access, target_access, VK_QUEUE_FAMILY_IGNORED,
                                             VK_QUEUE_FAMILY_IGNORED, *buffer.buffer, 0, buffer.size);
    commands.pipelineBarrier(source_stage, target_stage, {}, {}, dependency, {});
  }

  vk::UniqueInstance instance_;
  vk::PhysicalDevice physical_;
  vk::UniqueDevice device_;
  vk::Queue queue_;
  std::uint32_t queue_family_ = 0;
  Pipeline accumulate_;
  Pipeline normalize_;
};

std::vector<std::uint16_t> compare(const SoftwareVulkan& vulkan, const char* name, const Job& job) {
  const auto expected = job.oracle();
  auto actual = vulkan.splat(job);
  const auto plane = job.shape.plane();
  require(actual.size() == expected.size(), "taille de sortie inattendue");
  float color_error = 0;
  float coverage_error = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const float got = widen(actual[i]);
    require(std::isfinite(expected[i]) && std::isfinite(got), "sortie non finie");
    const float error = std::abs(got - expected[i]);
    if (i < plane * job.shape.channels)
      color_error = std::max(color_error, error);
    else
      coverage_error = std::max(coverage_error, error);
  }
  std::printf("%s : %zu valeurs, max plans %.8g, max couverture %.8g\n", name, expected.size(),
              static_cast<double>(color_error), static_cast<double>(coverage_error));
  require(std::max(color_error, coverage_error) < 0.001F, "erreur face au splat CPU indépendant");
  return actual;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 3, "attendu : modules SPIR-V accumulation et normalisation");
    const SoftwareVulkan vulkan(argv[1], argv[2]);
    const Job above = border_job();
    Job rounded = above;
    std::ranges::transform(rounded.flow, rounded.flow.begin(),
                           [](float value) { return widen(half(value)); });
    Job below = above;
    const auto edge = above.shape.width * 3;
    const auto coverage = above.shape.channels * above.shape.plane() + edge;
    below.flow[edge] = -1.0001F;
    const auto legacy_pixels = compare(vulkan, "Bord XY arrondi FP16", rounded);
    const auto above_pixels = compare(vulkan, "Bord XY FP32 A", above);
    const auto below_pixels = compare(vulkan, "Bord XY FP32 B", below);
    for (const auto i : {edge, coverage}) {
      require(
          widen(legacy_pixels[i]) == 0.0F && widen(above_pixels[i]) > 0.99F && widen(below_pixels[i]) == 0.0F,
          "la mire ne distingue pas les chemins au bord");
    }
    std::printf("Bord plan 0 et couverture : 0 / %.8g / 0, 0 / %.8g / 0\n",
                static_cast<double>(widen(above_pixels[edge])),
                static_cast<double>(widen(above_pixels[coverage])));
    compare(vulkan, "Niveau 1 RGB, côté 0, s=0,25", weighted_job(3, 0, true));
    compare(vulkan, "Niveau 1 caractéristiques, côté 1, s=0,75", weighted_job(64, 1, true));
    compare(vulkan, "Niveau 2 caractéristiques, côté 1, s=0,75", weighted_job(128, 1, false));
    compare(vulkan, "Niveau 3 caractéristiques, côté 1, s=0,75", weighted_job(192, 1, false));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
