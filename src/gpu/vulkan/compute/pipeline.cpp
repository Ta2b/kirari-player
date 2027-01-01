#include "gpu/vulkan/compute/pipeline.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <format>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <spdlog/logger.h>

#include "core/parallel.h"
#include "core/xxh64.h"
#include "gpu/vulkan/compute/refuse.h"
#include "gpu/vulkan/compute/spirv_access.h"
#include "gpu/vulkan/compute/spirv_rounding.h"
#include "kirari_vk_compute_spirv.h"

namespace kirari::gpu::vk {

Pipeline::~Pipeline() {
  // A GPU taken as stuck keeps its objects, like buffers, images and semaphores: a recording whose end of
  // life waited in vain may still use them.
  const DeviceFunctions& fn = context_.fn();
  const VkDevice device = context_.device();
  const auto destroy = [&fn, device, pipeline = pipeline_, layout = layout_, set_layout = set_layout_] {
    if (pipeline != VK_NULL_HANDLE) fn.vkDestroyPipeline(device, pipeline, nullptr);
    if (layout != VK_NULL_HANDLE) fn.vkDestroyPipelineLayout(device, layout, nullptr);
    if (set_layout != VK_NULL_HANDLE) fn.vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
  };
  if (context_.stalled()) {
    context_.retire(destroy);  // deferred to the end of the context
    return;
  }
  destroy();
}

// --- Pipeline cache on disk ---

namespace {

constexpr std::size_t kSumBytes = sizeof(std::uint64_t);
constexpr std::size_t kHeaderBytes = 16 + VK_UUID_SIZE;  // VkPipelineCacheHeaderVersionOne

// True when the SPIR-V module declares OpCapability CooperativeMatrixKHR (opcode 17, operand 6022).
bool spirv_uses_coopmat(std::span<const std::uint32_t> words) {
  constexpr std::uint32_t kOpCapability = 17U;
  constexpr std::uint32_t kCapCooperativeMatrixKHR = 6022U;
  for (std::size_t i = 5; i < words.size();) {
    const std::uint32_t word_count = words[i] >> 16U;
    const std::uint32_t opcode = words[i] & 0xFFFFU;
    if (word_count == 0U || i + word_count > words.size() || opcode != kOpCapability) break;
    if (word_count >= 2U && words[i + 1U] == kCapCooperativeMatrixKHR) return true;
    i += word_count;
  }
  return false;
}

std::uint32_t word_at(std::span<const std::byte> bytes, std::size_t at) {
  std::uint32_t word = 0;
  std::memcpy(&word, bytes.data() + at, sizeof(word));
  return word;
}

bool has_statistics(const VkContext& context) {
  return std::ranges::contains(context.caps().extensions,
                               std::string_view(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME));
}

// The compiler statistics of a pipeline (KIRARI_AB_VK_PIPELINE_STATS, context_create.cpp), one line in the
// log: registers, local memory (spill), shared memory. The names are the driver's.
void log_statistics(const VkContext& context, VkPipeline pipeline, std::string_view shader,
                    std::span<const std::uint32_t> constants) {
  const VkDevice device = context.device();
  const auto get = [&](const char* name) {
    return context.instance_functions().vkGetDeviceProcAddr(device, name);
  };
  const auto statistics =
      reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(get("vkGetPipelineExecutableStatisticsKHR"));
  if (statistics == nullptr) return;
  const VkPipelineExecutableInfoKHR info{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = pipeline, .executableIndex = 0};
  std::uint32_t count = 0;
  if (statistics(device, &info, &count, nullptr) != VK_SUCCESS) return;
  std::vector<VkPipelineExecutableStatisticKHR> values(
      count, VkPipelineExecutableStatisticKHR{.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
  if (statistics(device, &info, &count, values.data()) != VK_SUCCESS) return;
  std::string line;
  for (const VkPipelineExecutableStatisticKHR& v : values) {
    line += std::format(" | {}=", v.name);
    switch (v.format) {
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
        line += v.value.b32 ? "1" : "0";
        break;
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
        line += std::to_string(v.value.i64);
        break;
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
        line += std::to_string(v.value.u64);
        break;
      default:
        line += std::format("{:g}", v.value.f64);
        break;
    }
  }
  std::string spec;
  for (const std::uint32_t c : constants) spec += std::format("{},", c);
  context.log().info("pipeline statistics {} [{}]{}", shader, spec, line);
}

}  // namespace

std::vector<std::byte> seal_pipeline_cache(std::vector<std::byte> driver) {
  if (driver.empty()) return driver;
  const std::uint64_t sum = core::xxh64(driver);
  const auto* raw = reinterpret_cast<const std::byte*>(&sum);  // NOLINT(*-reinterpret-cast)
  driver.insert(driver.end(), raw, raw + kSumBytes);
  return driver;
}

std::span<const std::byte> open_pipeline_cache(std::span<const std::byte> file, std::uint32_t vendor_id,
                                               std::uint32_t device_id, const DeviceUuid& cache_uuid) {
  if (file.size() < kHeaderBytes + kSumBytes) return {};
  const std::span<const std::byte> driver = file.first(file.size() - kSumBytes);
  std::uint64_t sum = 0;
  std::memcpy(&sum, file.data() + driver.size(), kSumBytes);
  if (sum != core::xxh64(driver)) return {};
  const std::uint32_t header_size = word_at(driver, 0);
  if (header_size < kHeaderBytes || header_size > driver.size()) return {};
  if (word_at(driver, 4) != VK_PIPELINE_CACHE_HEADER_VERSION_ONE) return {};
  if (word_at(driver, 8) != vendor_id || word_at(driver, 12) != device_id) return {};
  if (std::memcmp(driver.data() + 16, cache_uuid.data(), cache_uuid.size()) != 0) return {};
  return driver;
}

std::expected<std::unique_ptr<PipelineCache>, Refusal> PipelineCache::create(
    const VkContext& context, std::span<const std::byte> initial) {
  std::unique_ptr<PipelineCache> cache(new PipelineCache(context));
  const VkPipelineCacheCreateInfo info{.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                                       .initialDataSize = initial.size(),
                                       .pInitialData = initial.data()};
  if (auto ok = check(context.fn().vkCreatePipelineCache(context.device(), &info, nullptr, &cache->cache_),
                      "vkCreatePipelineCache");
      !ok) {
    return std::unexpected(ok.error());
  }
  return cache;
}

std::vector<std::byte> PipelineCache::serialize() const {
  std::size_t size = 0;
  const DeviceFunctions& fn = context_.fn();
  if (fn.vkGetPipelineCacheData(context_.device(), cache_, &size, nullptr) != VK_SUCCESS || size == 0)
    return {};
  std::vector<std::byte> bytes(size);
  if (fn.vkGetPipelineCacheData(context_.device(), cache_, &size, bytes.data()) != VK_SUCCESS) return {};
  bytes.resize(size);
  return bytes;
}

PipelineCache::~PipelineCache() {
  pipelines_.clear();
  const DeviceFunctions& fn = context_.fn();
  const VkDevice device = context_.device();
  const auto destroy = [&fn, device, modules = modules_, samplers = samplers_, cache = cache_] {
    for (const auto& [name, module] : modules) fn.vkDestroyShaderModule(device, module, nullptr);
    for (const VkSampler sampler : samplers)
      if (sampler != VK_NULL_HANDLE) fn.vkDestroySampler(device, sampler, nullptr);
    if (cache != VK_NULL_HANDLE) fn.vkDestroyPipelineCache(device, cache, nullptr);
  };
  if (context_.stalled()) {  // modules, samplers and cache stay, like the pipelines
    context_.retire(destroy);
    return;
  }
  destroy();
}

// --- Sampler and modules ---

std::size_t PipelineCache::sampler_of(const PipelineDesc& desc) {
  if (!desc.linear) return 0;
  return desc.zeros_outside ? 2 : 1;
}

std::expected<VkSampler, Refusal> PipelineCache::sampler(std::size_t which) {
  VkSampler& sampler = samplers_[which];
  if (sampler != VK_NULL_HANDLE) return sampler;
  // The coordinates of the linear ones are in texels: divided by the size of the image, those of a texel's
  // centre come back a hair off, and a unit that cuts its weights blends the neighbour in.
  const bool linear = which != 0;
  const VkFilter filter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
  const VkSamplerAddressMode outside =
      which == 2 ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  const VkSamplerCreateInfo info{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                                 .magFilter = filter,
                                 .minFilter = filter,
                                 .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                 .addressModeU = outside,
                                 .addressModeV = outside,
                                 .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                 .maxLod = 0.0F,
                                 .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                                 .unnormalizedCoordinates = linear ? VK_TRUE : VK_FALSE};
  if (auto ok = check(context_.fn().vkCreateSampler(context_.device(), &info, nullptr, &sampler),
                      "vkCreateSampler");
      !ok) {
    return std::unexpected(ok.error());
  }
  return sampler;
}

std::expected<VkShaderModule, Refusal> PipelineCache::module(std::string_view shader,
                                                             std::span<const std::uint32_t> spirv) {
  if (const auto found = modules_.find(shader); found != modules_.end()) return found->second;
  const std::span<const std::uint32_t> words = spirv.empty() ? spirv::words(shader) : spirv;
  if (words.empty()) {
    return refuse(RefusalCode::FeatureUnavailable,
                  std::format("shader {} missing from the embedded SPIR-V", shader));
  }
  std::vector<std::uint32_t> rounded;
  if (context_.caps().float16_to_nearest) rounded = spirv_float16_to_nearest(words);
  const std::span<const std::uint32_t> code =
      rounded.empty() ? words : std::span<const std::uint32_t>(rounded);
  const VkShaderModuleCreateInfo info{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                      .codeSize = code.size_bytes(),
                                      .pCode = code.data()};
  VkShaderModule module = VK_NULL_HANDLE;
  if (auto ok = check(context_.fn().vkCreateShaderModule(context_.device(), &info, nullptr, &module),
                      std::format("vkCreateShaderModule({})", shader));
      !ok) {
    return std::unexpected(ok.error());
  }
  modules_.emplace(std::string(shader), module);
  readonly_.emplace(std::string(shader), spirv_readonly_bindings(words));
  return module;
}

// --- Pipeline construction ---

std::expected<std::unique_ptr<Pipeline>, Refusal> PipelineCache::build(const PipelineDesc& desc,
                                                                       VkShaderModule module) const {
  const DeviceFunctions& fn = context_.fn();
  const VkDevice device = context_.device();
  std::unique_ptr<Pipeline> pipeline(new Pipeline(context_));
  pipeline->name_ = std::string(desc.shader);
  pipeline->buffers_ = desc.buffers;
  pipeline->images_ = desc.images;
  pipeline->sampled_ = desc.sampled;
  pipeline->push_bytes_ = desc.push_bytes;
  if (const auto found = readonly_.find(desc.shader); found != readonly_.end())
    pipeline->readonly_ = found->second;

  std::vector<VkDescriptorSetLayoutBinding> bindings;
  bindings.reserve(std::size_t{desc.buffers} + desc.images + desc.sampled);
  for (std::uint32_t i = 0; i < desc.buffers + desc.images + desc.sampled; ++i) {
    const bool sampled = i >= desc.buffers + desc.images;
    bindings.push_back({.binding = i,
                        .descriptorType = i < desc.buffers ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                          : sampled        ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                           : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                        .descriptorCount = 1,
                        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                        .pImmutableSamplers = sampled ? &samplers_[sampler_of(desc)] : nullptr});
  }
  const VkDescriptorSetLayoutCreateInfo set_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                                 .bindingCount = static_cast<std::uint32_t>(bindings.size()),
                                                 .pBindings = bindings.data()};
  if (auto ok = check(fn.vkCreateDescriptorSetLayout(device, &set_info, nullptr, &pipeline->set_layout_),
                      "vkCreateDescriptorSetLayout");
      !ok) {
    return std::unexpected(ok.error());
  }
  const VkPushConstantRange push{
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = desc.push_bytes};
  const VkPipelineLayoutCreateInfo layout_info{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                               .setLayoutCount = 1,
                                               .pSetLayouts = &pipeline->set_layout_,
                                               .pushConstantRangeCount = desc.push_bytes > 0 ? 1U : 0U,
                                               .pPushConstantRanges = &push};
  if (auto ok = check(fn.vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline->layout_),
                      "vkCreatePipelineLayout");
      !ok) {
    return std::unexpected(ok.error());
  }

  std::vector<VkSpecializationMapEntry> entries;
  entries.reserve(desc.constants.size());
  for (std::uint32_t i = 0; i < desc.constants.size(); ++i) {
    entries.push_back({.constantID = i, .offset = i * 4, .size = sizeof(std::uint32_t)});
  }
  const VkSpecializationInfo specialization{.mapEntryCount = static_cast<std::uint32_t>(entries.size()),
                                            .pMapEntries = entries.data(),
                                            .dataSize = desc.constants.size_bytes(),
                                            .pData = desc.constants.data()};
  // A device with a single size is not asked for it (DeviceCaps::min_subgroup_size).
  const DeviceCaps& caps = context_.caps();
  const bool chosen = desc.subgroup_size != 0 && caps.min_subgroup_size != caps.max_subgroup_size;
  const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
      .requiredSubgroupSize = desc.subgroup_size};
  VkComputePipelineCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage =
          {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .pNext = chosen ? &required : nullptr,
           // Require full subgroups whenever subgroup size is fixed or the shader uses cooperative matrices
           // (satisfies VUID-RuntimeSpirv-OpTypeCooperativeMatrixKHR-10770 across all drivers).
           .flags =
               (desc.subgroup_size != 0 ||
                (caps.enabled.compute_full_subgroups && spirv_uses_coopmat(desc.spirv)))
                   ? VkPipelineShaderStageCreateFlags{VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT}
                   : VkPipelineShaderStageCreateFlags{0},
           .stage = VK_SHADER_STAGE_COMPUTE_BIT,
           .module = module,
           .pName = "main",
           .pSpecializationInfo = entries.empty() ? nullptr : &specialization},
      .layout = pipeline->layout_};
  info.flags = has_statistics(context_) ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0;
  VkPipelineCreationFeedback feedback{};
  const VkPipelineCreationFeedbackCreateInfo told{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
      .pPipelineCreationFeedback = &feedback};
  if (caps.api_version >= VK_API_VERSION_1_3) info.pNext = &told;
  if (auto ok = check(fn.vkCreateComputePipelines(device, cache_, 1, &info, nullptr, &pipeline->pipeline_),
                      std::format("vkCreateComputePipelines({})", desc.shader));
      !ok) {
    return std::unexpected(ok.error());
  }
  constexpr VkPipelineCreationFeedbackFlags kFound =
      VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT |
      VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT;
  pipeline->found_ = (feedback.flags & kFound) == kFound;
  return pipeline;
}

std::expected<VkShaderModule, Refusal> PipelineCache::needs(const PipelineDesc& desc) {
  if (desc.push_bytes % 4 != 0) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("{}: push of {} B, multiple of 4 expected", desc.shader, desc.push_bytes));
  }
  if (desc.push_bytes > context_.caps().max_push_constants) {
    return refuse(RefusalCode::FeatureUnavailable,
                  std::format("{}: push of {} B, the device allows {}", desc.shader, desc.push_bytes,
                              context_.caps().max_push_constants));
  }
  if (const DeviceCaps& caps = context_.caps();
      desc.subgroup_size != 0 &&
      (!caps.enabled.subgroup_size_control || !caps.enabled.compute_full_subgroups ||
       desc.subgroup_size < caps.min_subgroup_size || desc.subgroup_size > caps.max_subgroup_size ||
       !std::has_single_bit(desc.subgroup_size))) {
    return refuse(RefusalCode::FeatureUnavailable,
                  std::format("{}: subgroups of {} required, the device allows {} to {}", desc.shader,
                              desc.subgroup_size, caps.min_subgroup_size, caps.max_subgroup_size));
  }
  if (desc.sampled > 0) {
    if (auto made = sampler(sampler_of(desc)); !made) return std::unexpected(made.error());
  }
  return module(desc.shader, desc.spirv);
}

const Pipeline* PipelineCache::add(Key key, std::unique_ptr<Pipeline> pipeline, const PipelineDesc& desc) {
  if (has_statistics(context_)) log_statistics(context_, pipeline->handle(), desc.shader, desc.constants);
  context_.log().debug("pipeline {} created ({} constants)", desc.shader, desc.constants.size());
  if (!pipeline->found_) ++compiled_;
  return pipelines_.emplace(std::move(key), std::move(pipeline)).first->second.get();
}

// --- Requests ---

PipelineCache::Key PipelineCache::key_of(const PipelineDesc& desc) {
  return {std::string(desc.shader), std::vector<std::uint32_t>(desc.constants.begin(), desc.constants.end()),
          desc.subgroup_size};
}

std::expected<const Pipeline*, Refusal> PipelineCache::get(const PipelineDesc& desc) {
  Key key = key_of(desc);
  if (const auto found = pipelines_.find(key); found != pipelines_.end()) {
    const Pipeline& p = *found->second;
    if (p.buffers() != desc.buffers || p.images() != desc.images || p.sampled() != desc.sampled ||
        p.push_bytes() != desc.push_bytes) {
      return refuse(RefusalCode::InputMismatch,
                    std::format("{}: {} buffers, {} images, {} sampled and {} B of push requested, "
                                "{}, {}, {} and {} already created",
                                desc.shader, desc.buffers, desc.images, desc.sampled, desc.push_bytes,
                                p.buffers(), p.images(), p.sampled(), p.push_bytes()));
    }
    return &p;
  }
  auto module = needs(desc);
  if (!module) return std::unexpected(module.error());
  auto pipeline = build(desc, *module);
  if (!pipeline) return std::unexpected(pipeline.error());
  return add(std::move(key), std::move(*pipeline), desc);
}

void PipelineCache::prepare(std::span<const PipelineDesc> descs, const PipelineWatch& watch) {
  struct Missing {
    const PipelineDesc* desc = nullptr;
    VkShaderModule module = VK_NULL_HANDLE;
    std::unique_ptr<Pipeline> pipeline;
  };
  std::map<Key, Missing> missing;
  std::vector<Missing*> order;
  for (const PipelineDesc& desc : descs) {
    Key key = key_of(desc);
    if (pipelines_.contains(key) || missing.contains(key)) continue;
    const auto module = needs(desc);
    if (!module) continue;
    order.push_back(
        &missing.emplace(std::move(key), Missing{.desc = &desc, .module = *module}).first->second);
  }
  if (order.empty()) return;
  std::atomic<std::size_t> done{0};
  const std::thread::id caller = std::this_thread::get_id();
  in_parallel("pipelines", order.size(), working_threads(kPipelineThreads), [&](std::size_t k) {
    if (watch.stop.stop_requested()) return;
    if (auto made = build(*order[k]->desc, order[k]->module)) order[k]->pipeline = std::move(*made);
    const std::size_t now = ++done;
    if (watch.report && std::this_thread::get_id() == caller) watch.report(now, order.size());
  });
  if (watch.report) watch.report(done, order.size());
  for (auto& [key, one] : missing)
    if (one.pipeline) add(key, std::move(one.pipeline), *one.desc);
}

bool PipelineCache::rehearses(const PipelineDesc& desc) {
  if (rehearsal_ == nullptr) return false;
  rehearsal_->try_emplace(key_of(desc), desc);
  return true;
}

void PipelineCache::rehearse(const std::function<void()>& record) {
  std::map<Key, PipelineDesc> asked;
  rehearsal_ = &asked;
  record();
  rehearsal_ = nullptr;
  std::vector<PipelineDesc> descs;
  for (const auto& [key, desc] : asked) {
    descs.push_back(desc);
    descs.back().shader = std::get<0>(key);
    descs.back().constants = std::get<1>(key);
  }
  prepare(descs);
}

}  // namespace kirari::gpu::vk
