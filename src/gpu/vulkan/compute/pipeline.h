// Compute pipelines from embedded SPIR-V (kirari_add_spirv), with their specialization constants. Fixed
// layout: one descriptor set, storage buffers at bindings 0..n−1 then storage images at the following ones,
// and a push constant block. The cache keeps in memory each pipeline created, by shader and constants, and a
// VkPipelineCache.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

struct PipelineDesc {
  std::string_view shader;                   // embedded name, variant included ("resample_f16")
  std::span<const std::uint32_t> constants;  // specialization constants 0..n−1, 32 bits each
  std::uint32_t buffers = 0;                 // storage buffers, bindings 0..buffers−1
  // They are uniform buffers instead: weights that each instruction reads where they are, at a place that the
  // compiler knows. The kernel then reaches the rest by address (Recorder::dispatch_reaching).
  bool uniform = false;
  std::uint32_t images = 0;                  // storage images, bindings buffers..buffers+images−1
  // Sampled images (sampler2D), bindings buffers+images..buffers+images+sampled−1: the planes of a decoded
  // frame, read by texelFetch, or what a glue interpolates (linear).
  std::uint32_t sampled = 0;
  // The sampled images are read between their texels: linear filter, coordinates in texels (textureLod).
  bool linear = false;
  // With linear: what lies outside an image is worth zero, its alpha too, instead of the nearest edge.
  bool zeros_outside = false;
  std::uint32_t push_bytes = 0;  // size of the push_constant block, a multiple of 4
  // SPIR-V of another module (the Vulkan engine's shaders), which must live as long as the cache; empty: the
  // base's embedded shader named shader.
  std::span<const std::uint32_t> spirv;
  // Required subgroup size (VkPipelineShaderStageRequiredSubgroupSizeCreateInfo), within the device's
  // [min_subgroup_size, max_subgroup_size]; 0: the driver's.
  std::uint32_t subgroup_size = 0;
};

class Pipeline {
 public:
  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;
  Pipeline(Pipeline&&) = delete;
  Pipeline& operator=(Pipeline&&) = delete;
  ~Pipeline();

  VkPipeline handle() const { return pipeline_; }
  VkPipelineLayout layout() const { return layout_; }
  VkDescriptorSetLayout set_layout() const { return set_layout_; }
  const std::string& name() const { return name_; }
  std::uint32_t buffers() const { return buffers_; }
  bool uniform() const { return uniform_; }  // PipelineDesc::uniform
  std::uint32_t images() const { return images_; }
  std::uint32_t sampled() const { return sampled_; }
  std::uint32_t push_bytes() const { return push_bytes_; }
  // The buffer of binding i is only read by the shader (spirv_access.h).
  bool reads_only(std::uint32_t i) const { return i < 64 && ((readonly_ >> i) & 1U) != 0; }

 private:
  friend class PipelineCache;
  explicit Pipeline(const VkContext& context) : context_(context) {}

  const VkContext& context_;
  std::string name_;
  std::uint32_t buffers_ = 0;
  bool uniform_ = false;
  std::uint32_t images_ = 0;
  std::uint32_t sampled_ = 0;
  std::uint32_t push_bytes_ = 0;
  std::uint64_t readonly_ = 0;
  bool found_ = false;  // in the VkPipelineCache, says the driver
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
};

// The pipeline cache file: the driver's bytes followed by their xxHash64 sum. A sealed file with another sum
// (FNV-1a before) does not pass: the cache starts from nothing, once.
std::vector<std::byte> seal_pipeline_cache(std::vector<std::byte> driver);
// The driver's bytes of a sealed file, if it is whole (correct sum) and its header
// (VkPipelineCacheHeaderVersionOne) is that of this device and this driver (pipelineCacheUUID); empty
// otherwise: the cache starts from nothing. Some drivers crashed on the cache of another of their versions.
std::span<const std::byte> open_pipeline_cache(std::span<const std::byte> file, std::uint32_t vendor_id,
                                               std::uint32_t device_id, const DeviceUuid& cache_uuid);

// The threads that create pipelines together (PipelineCache::prepare), the calling one included.
inline constexpr unsigned kPipelineThreads = 8;

// Stop and progress of PipelineCache::prepare. The stop is read before each pipeline; report receives, on the
// calling thread alone, how many of the missing pipelines are done.
struct PipelineWatch {
  std::stop_token stop;
  std::function<void(std::size_t done, std::size_t missing)> report;
};

class PipelineCache {
 public:
  // `initial`: the bytes of a cache saved by serialize(); the driver ignores those that are not its own
  // (another device, another driver).
  static std::expected<std::unique_ptr<PipelineCache>, Refusal> create(
      const VkContext& context, std::span<const std::byte> initial = {});
  // The driver's cache as it is saved; empty if the driver does not return it.
  std::vector<std::byte> serialize() const;

  PipelineCache(const PipelineCache&) = delete;
  PipelineCache& operator=(const PipelineCache&) = delete;
  PipelineCache(PipelineCache&&) = delete;
  PipelineCache& operator=(PipelineCache&&) = delete;
  ~PipelineCache();

  // The pipeline of this shader and these constants, created at the first request. Valid as long as the cache
  // lives. Refusal: FeatureUnavailable (shader missing, push constants beyond the limit), InputMismatch
  // (layout different from that of a previous request, or push not a multiple of 4), VulkanCallFailed.
  std::expected<const Pipeline*, Refusal> get(const PipelineDesc& desc);

  // Creates together, on kPipelineThreads threads at the most, the pipelines of this list that the cache does
  // not have: a driver takes tenths of a second for each at the first opening of a network. One that fails is
  // left out, as are those that a stop finds not begun: get() creates it again, and says why.
  void prepare(std::span<const PipelineDesc> descs, const PipelineWatch& watch = {});

  // Plays record once for the pipelines that it asks for, which are then created together: during the
  // rehearsal, run() (kernel_dispatch.h) dispatches nothing. What record makes is not to be submitted, and
  // the views that it binds can be empty.
  void rehearse(const std::function<void()>& record);
  // Of run(): true during a rehearsal, which notes the pipeline.
  bool rehearses(const PipelineDesc& desc);

  std::size_t size() const { return pipelines_.size(); }
  // Those that the driver did not find in its cache: serialize() has nothing more to say as long as this
  // number stays.
  std::size_t compiled() const { return compiled_; }
  std::size_t shader_modules() const { return modules_.size(); }

 private:
  using Key = std::tuple<std::string, std::vector<std::uint32_t>, std::uint32_t>;
  static Key key_of(const PipelineDesc& desc);

  explicit PipelineCache(const VkContext& context) : context_(context) {}
  // The immutable sampler of a pipeline's sampled images, of kSamplers: created at the first request.
  static std::size_t sampler_of(const PipelineDesc& desc);
  std::expected<VkSampler, Refusal> sampler(std::size_t which);
  std::expected<VkShaderModule, Refusal> module(std::string_view shader,
                                                std::span<const std::uint32_t> spirv);
  // What build() reads of the cache, created here: the shader's module and the sampler. Refusal: those of
  // get() before any pipeline is created.
  std::expected<VkShaderModule, Refusal> needs(const PipelineDesc& desc);
  // Reads the cache without changing it: several can run at once.
  std::expected<std::unique_ptr<Pipeline>, Refusal> build(const PipelineDesc& desc,
                                                          VkShaderModule module) const;
  const Pipeline* add(Key key, std::unique_ptr<Pipeline> pipeline, const PipelineDesc& desc);

  const VkContext& context_;
  VkPipelineCache cache_ = VK_NULL_HANDLE;
  static constexpr std::size_t kSamplers = 3;  // nearest, linear, linear with zeros outside
  std::array<VkSampler, kSamplers> samplers_{};
  std::map<std::string, VkShaderModule, std::less<>> modules_;
  std::map<std::string, std::uint64_t, std::less<>> readonly_;  // per module, spirv_readonly_bindings
  std::map<Key, std::unique_ptr<Pipeline>> pipelines_;
  std::size_t compiled_ = 0;
  // During a rehearsal, the pipelines asked for, their name and their constants in the key.
  std::map<Key, PipelineDesc>* rehearsal_ = nullptr;
};

}  // namespace kirari::gpu::vk
