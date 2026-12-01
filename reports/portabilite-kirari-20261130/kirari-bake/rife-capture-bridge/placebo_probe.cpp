#include "placebo_probe.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include <libplacebo/dispatch.h>
#include <libplacebo/log.h>
#include <libplacebo/shaders/sampling.h>

#include "app/play/placebo_impl.h"
#include "app/play/vulkan_share.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/sync.h"

namespace kirari::bake {
namespace {
namespace vk = gpu::vk;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <typename T>
T checked(std::expected<T, Refusal> value) {
  if (!value) throw std::runtime_error(value.error().detail);
  if constexpr (!std::is_void_v<T>) return std::move(*value);
}

std::vector<std::uint32_t> read_shader(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto size = input.tellg();
  require(size > 0 && size <= 64 * 1024 && size % 4 == 0, "taille SPIR-V de l'anneau invalide");
  std::vector<std::uint32_t> words(static_cast<std::size_t>(size) / 4);
  input.seekg(0);
  require(static_cast<bool>(input.read(reinterpret_cast<char*>(words.data()), size)),
          "SPIR-V de l'anneau illisible");
  return words;
}

struct NcnnQueue {
  pl_vulkan device = nullptr;
  std::atomic<std::uint64_t> submits = 0;
};

void lock_engine_queue(void* data, std::uint32_t family, std::uint32_t index) {
  const auto& queue = *static_cast<NcnnQueue*>(data);
  queue.device->lock_queue(queue.device, family, index);
}

void lock_queue(void* data, std::uint32_t family, std::uint32_t index) {
  lock_engine_queue(data, family, index);
  auto& queue = *static_cast<NcnnQueue*>(data);
  queue.submits.fetch_add(1, std::memory_order_relaxed);
}

void unlock_queue(void* data, std::uint32_t family, std::uint32_t index) {
  const auto& queue = *static_cast<NcnnQueue*>(data);
  queue.device->unlock_queue(queue.device, family, index);
}
}  // namespace

struct PlaceboProbe::State {
  pl_log log = nullptr;
  pl_vk_inst instance = nullptr;
  pl_vulkan placebo = nullptr;
  std::unique_ptr<app::play::VulkanShare> share;
  NcnnQueue ncnn_queue;
  std::unique_ptr<vk::VkContext> context;
  std::unique_ptr<vk::MemoryAllocator> memory;
  std::optional<vk::TimelineSemaphore> done;
  std::optional<vk::TimelineSemaphore> decoded;
  std::uint64_t decoded_value = 0;
  std::vector<std::uint32_t> shader;
  std::unique_ptr<vk::PipelineCache> pipelines;
  app::play::PlaceboRing ring;
  GpuDevice gpu;
  GpuDevice engine_gpu;
  RingSlotDesc slot;
  VkImageView view = VK_NULL_HANDLE;
  std::uint64_t released = 0;

  ~State() {
    if (placebo != nullptr) {
      if (context != nullptr) (void)context->settle();
      pl_gpu_finish(placebo->gpu);
      if (view != VK_NULL_HANDLE) context->fn().vkDestroyImageView(context->device(), view, nullptr);
      ring.clear(placebo->gpu);
    }
    pipelines.reset();
    decoded.reset();
    done.reset();
    memory.reset();
    context.reset();
    share.reset();
    pl_vulkan_destroy(&placebo);
    pl_vk_inst_destroy(&instance);
    pl_log_destroy(&log);
  }
};

PlaceboProbe::PlaceboProbe(int width, int height, const std::filesystem::path& ring_shader,
                           bool enable_decode, bool enable_matrix)
    : state_(std::make_unique<State>()) {
  require(width > 0 && height > 0, "dimensions de présentation invalides");
  auto& s = *state_;
  pl_log_params logs{};
  logs.log_level = PL_LOG_WARN;
  s.log = pl_log_create(PL_API_VER, &logs);
  pl_vulkan_params params = pl_vulkan_default_params;
  params.device_name = "NVIDIA GeForce RTX 4070 Ti";
  params.queue_count = 1;
  constexpr std::array video_extensions{
      VK_KHR_VIDEO_QUEUE_EXTENSION_NAME,         VK_KHR_VIDEO_DECODE_QUEUE_EXTENSION_NAME,
      VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME,   VK_KHR_VIDEO_DECODE_H265_EXTENSION_NAME,
      VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME,    VK_KHR_VIDEO_DECODE_VP9_EXTENSION_NAME,
      VK_KHR_VIDEO_MAINTENANCE_1_EXTENSION_NAME, VK_KHR_VIDEO_MAINTENANCE_2_EXTENSION_NAME,
  };
  std::vector<const char*> optional_extensions;
  if (enable_decode) {
    s.instance = pl_vk_inst_create(s.log, &pl_vk_inst_default_params);
    require(s.instance != nullptr, "instance Vulkan vidéo indisponible");
    params.instance = s.instance->instance;
    params.get_proc_addr = s.instance->get_proc_addr;
    optional_extensions.assign(video_extensions.begin(), video_extensions.end());
    params.extra_queues = app::play::kVideoQueueFlags;
  }
  VkPhysicalDevice16BitStorageFeatures storage{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
  storage.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceVulkanMemoryModelFeatures memory_model{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, &matrix};
  VkPhysicalDeviceShaderFloat16Int8Features fp16{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, &memory_model};
  if (enable_matrix) {
    optional_extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    matrix.cooperativeMatrix = VK_TRUE;
    memory_model.vulkanMemoryModel = VK_TRUE;
    memory_model.vulkanMemoryModelDeviceScope = VK_TRUE;
    fp16.shaderFloat16 = VK_TRUE;
    storage.pNext = &fp16;
  }
  params.opt_extensions = optional_extensions.data();
  params.num_opt_extensions = static_cast<int>(optional_extensions.size());
  VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &storage};
  params.features = &features;
  s.placebo = pl_vulkan_create(s.log, &params);
  require(s.placebo != nullptr, "libplacebo ne peut pas créer le périphérique");
  const pl_vulkan pl = s.placebo;
  require(pl->lock_queue != nullptr && pl->unlock_queue != nullptr && pl->queue_compute.count > 0,
          "file compute libplacebo indisponible");
  const std::uint32_t family = pl->queue_compute.index;
  if (enable_decode) s.share = checked(app::play::VulkanShare::create(s.instance, pl));
  vk::AdoptedDevice adopted;
  adopted.get_instance_proc_addr = pl->get_proc_addr;
  adopted.instance = pl->instance;
  adopted.physical_device = pl->phys_device;
  adopted.device = pl->device;
  adopted.api_version = std::min(pl->api_version, static_cast<std::uint32_t>(VK_API_VERSION_1_3));
  adopted.queue_family = family;
  adopted.features = pl->features;
  for (int i = 0; i < pl->num_extensions; ++i) adopted.extensions.emplace_back(pl->extensions[i]);
  adopted.lock_queue = [pl, family] { pl->lock_queue(pl, family, 0); };
  adopted.unlock_queue = [pl, family] { pl->unlock_queue(pl, family, 0); };
  const auto api = adopted.api_version;
  auto extensions = adopted.extensions;
  s.context = checked(vk::VkContext::adopt(std::move(adopted)));
  require(s.context->caps().enabled.storage_buffer_16bit, "libplacebo n'a pas activé le stockage FP16");
  const auto& enabled = s.context->caps().enabled;
  require(!enable_matrix ||
              (enabled.cooperative_matrix && enabled.shader_float16 && enabled.vulkan_memory_model &&
               enabled.vulkan_memory_model_device_scope && s.context->caps().subgroup_size == 32),
          "le périphérique libplacebo n'a pas activé le profil de matrices FP16");
  s.memory = checked(vk::MemoryAllocator::create(*s.context));
  s.done.emplace(checked(vk::TimelineSemaphore::create(*s.context)));
  if (enable_decode) s.decoded.emplace(checked(vk::TimelineSemaphore::create(*s.context)));
  s.shader = read_shader(ring_shader);
  s.pipelines = checked(vk::PipelineCache::create(*s.context));

  s.gpu.api = GpuApi::Vulkan;
  s.gpu.uuid = s.context->caps().uuid;
  s.gpu.name = s.context->caps().device_name;
  s.gpu.pci_vendor = s.context->caps().vendor_id;
  s.gpu.pci_device = s.context->caps().device_id;
  auto& native = s.gpu.vulkan.emplace();
  native.instance = pl->instance;
  native.physical_device = pl->phys_device;
  native.device = pl->device;
  native.get_instance_proc_addr = reinterpret_cast<VoidFunction>(pl->get_proc_addr);
  native.api_version = api;
  native.device_extensions = std::move(extensions);
  native.enabled_features = pl->features;
  native.families.push_back({.index = family, .count = 1, .flags = queue_flags::kCompute});
  native.compute = {.family = family, .index = 0};
  native.graphics = {.family = pl->queue_graphics.index, .index = 0};
  s.ncnn_queue.device = pl;
  native.queue_context = &s.ncnn_queue;
  native.lock_queue = lock_queue;
  native.unlock_queue = unlock_queue;
  s.engine_gpu = s.gpu;
  s.engine_gpu.vulkan->lock_queue = lock_engine_queue;

  auto slots = checked(s.ring.create(pl->gpu, width, height, 1, false));
  require(slots.size() == 1 && slots.front().format == RingFormat::Rgba16Unorm, "slot RGBA16 indisponible");
  s.slot = slots.front();
  VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  info.image = reinterpret_cast<VkImage>(s.slot.image);
  info.viewType = VK_IMAGE_VIEW_TYPE_2D;
  info.format = VK_FORMAT_R16G16B16A16_UNORM;
  info.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1};
  require(s.context->fn().vkCreateImageView(s.context->device(), &info, nullptr, &s.view) == VK_SUCCESS,
          "vue du slot indisponible");
}

PlaceboProbe::~PlaceboProbe() = default;

const GpuDevice& PlaceboProbe::render() const {
  return state_->gpu;
}

const GpuDevice& PlaceboProbe::engine_render() const {
  return state_->engine_gpu;
}

const media::HwDeviceSource& PlaceboProbe::decode_device() const {
  require(state_->share != nullptr, "partage FFmpeg non demandé");
  return *state_->share;
}

PlaceboProbe::ReadyPoint PlaceboProbe::join_decoded(ReadyPoint first, ReadyPoint second) {
  auto& s = *state_;
  require(s.decoded.has_value() && first.semaphore != 0 && second.semaphore != 0 &&
              first.semaphore != second.semaphore && first.value > 0 && second.value > 0,
          "points des deux images vidéo invalides");
  const std::array waits{vk::TimelinePoint{reinterpret_cast<VkSemaphore>(first.semaphore), first.value},
                         vk::TimelinePoint{reinterpret_cast<VkSemaphore>(second.semaphore), second.value}};
  const std::array signals{s.decoded->at(s.decoded_value + 1)};
  checked(s.context->enqueue_join(waits, signals, 0));
  checked(s.context->flush());
  return {reinterpret_cast<std::uintptr_t>(s.decoded->handle()), ++s.decoded_value};
}

std::uintptr_t PlaceboProbe::completion() const {
  return reinterpret_cast<std::uintptr_t>(state_->done->handle());
}

std::uint64_t PlaceboProbe::ncnn_submissions() const {
  return state_->ncnn_queue.submits.load(std::memory_order_relaxed);
}

void PlaceboProbe::render_slot(std::uintptr_t buffer, std::size_t offset, std::size_t bytes,
                               std::uint64_t completion_value, const std::filesystem::path& result) {
  auto& s = *state_;
  const int width = s.slot.width, height = s.slot.height;
  require(buffer != 0 && bytes == static_cast<std::size_t>(width) * height * 6 && completion_value > 0,
          "vue RGB FP16 dense invalide");
  constexpr std::array<std::uint32_t, 1> precision{1};
  const auto* pipeline = checked(s.pipelines->get({.shader = "ring_store_f16",
                                                   .constants = precision,
                                                   .buffers = 1,
                                                   .images = 1,
                                                   .push_bytes = 8,
                                                   .spirv = s.shader}));
  auto recorder = checked(vk::Recorder::begin(*s.context, *s.memory));
  const std::array buffers{
      vk::BufferView{.buffer = reinterpret_cast<VkBuffer>(buffer), .offset = offset, .size = bytes}};
  const std::array images{s.view};
  const std::array size{static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)};
  checked(recorder.dispatch(*pipeline, buffers, images, std::as_bytes(std::span(size)),
                            {(size[0] + 15) / 16, (size[1] + 15) / 16, 1}));
  const auto commands = checked(recorder.finish());
  const auto semaphore = reinterpret_cast<VkSemaphore>(s.slot.semaphore);
  const auto ready = s.released + 1;
  const std::array waits{s.done->at(completion_value), vk::TimelinePoint{semaphore, s.released}};
  const std::array signals{vk::TimelinePoint{semaphore, ready}};
  checked(s.context->enqueue(*commands, s.released == 0 ? std::span(waits).first(1) : std::span(waits),
                             signals, 0));
  checked(s.context->flush());

  const auto pl_gpu = s.placebo->gpu;
  const RingFrame frame{.slot = s.slot.index, .generation = s.slot.generation, .ready_value = ready};
  const auto source = checked(s.ring.acquire(pl_gpu, frame));
  pl_tex_params params{};
  params.w = width;
  params.h = height;
  params.format = source->params.format;
  params.renderable = true;
  params.host_readable = true;
  pl_tex target = pl_tex_create(pl_gpu, &params);
  require(target != nullptr, "cible de contrôle libplacebo indisponible");
  const auto destroy_target = [&](const pl_tex_t* tex) { pl_tex_destroy(pl_gpu, &tex); };
  const std::unique_ptr<const pl_tex_t, decltype(destroy_target)> keep_target{target, destroy_target};
  pl_dispatch dispatch = pl_dispatch_create(s.log, pl_gpu);
  require(dispatch != nullptr, "enregistreur libplacebo indisponible");
  const auto destroy_dispatch = [](pl_dispatch_t* d) { pl_dispatch_destroy(&d); };
  const std::unique_ptr<pl_dispatch_t, decltype(destroy_dispatch)> keep_dispatch{dispatch, destroy_dispatch};
  auto shader = pl_dispatch_begin(dispatch);
  pl_sample_src sample{};
  sample.tex = source;
  pl_shader_sample_nearest(shader, &sample);
  pl_dispatch_params draw{};
  draw.shader = &shader;
  draw.target = target;
  require(pl_dispatch_finish(dispatch, &draw), "rendu libplacebo refusé");
  const auto free = s.ring.retire(pl_gpu, frame);
  require(free.semaphore_value == ready + 1 && free.generation == frame.generation, "retour du slot refusé");
  s.released = free.semaphore_value;
  std::vector<std::uint16_t> host(static_cast<std::size_t>(width) * height * 4);
  pl_tex_transfer_params transfer{};
  transfer.tex = target;
  transfer.ptr = host.data();
  transfer.row_pitch = static_cast<std::size_t>(width) * 8;
  require(pl_tex_download(pl_gpu, &transfer), "lecture d'oracle libplacebo refusée");
  checked(s.context->wait_on_host({semaphore, s.released}));
  std::ofstream output(result, std::ios::binary | std::ios::trunc);
  output.write(reinterpret_cast<const char*>(host.data()), host.size() * sizeof(host.front()));
  output.close();
  require(static_cast<bool>(output), "écriture du contrôle RGBA16 refusée");
}

}  // namespace kirari::bake
