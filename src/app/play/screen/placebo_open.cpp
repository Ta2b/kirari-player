// Opening and closing the libplacebo screen: SDL window, Vulkan instance and device (the backend's compute
// features, Vulkan Video for FFmpeg), swapchain, renderer, layers, and what the device can do (device_facts).
// Presentation in placebo_screen.cpp.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_video.h>
#include <SDL3/SDL_vulkan.h>
#include <libplacebo/cache.h>
#include <libplacebo/dispatch.h>
#include <libplacebo/log.h>
#include <libplacebo/renderer.h>
#include <libplacebo/swapchain.h>
#include <libplacebo/vulkan.h>

#include "app/play/player/close_watch.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/screen/engine_queue.h"
#include "app/play/screen/host_facts.h"
#include "app/play/screen/placebo_impl.h"
#include "app/play/screen/placebo_present.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/screen/queue_lanes.h"
#include "app/play/screen/window_size.h"
#include "app/play/session/osd_text.h"
#include "app/play/session/present_watch.h"
#include "chain/plan/gpu_tier.h"
#include "chain/plan/hdr_output.h"
#include "core/clock.h"
#include "core/file_sync.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "gpu/heap_use.h"

namespace kirari::app::play {
namespace {

// --- Swapchain, window and libplacebo log ---

// --swap-mode (cadence_watch.h): relaxed is relaxed FIFO, which presents a late frame at once.
VkPresentModeKHR vk_present_mode(SwapMode mode, spdlog::logger& channel) {
  if (mode != SwapMode::Fifo) channel.info("presentation: mode {} requested (--swap-mode)", name(mode));
  constexpr std::array<VkPresentModeKHR, 4> kModes{VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_MAILBOX_KHR,
                                                   VK_PRESENT_MODE_IMMEDIATE_KHR,
                                                   VK_PRESENT_MODE_FIFO_RELAXED_KHR};
  return kModes[static_cast<std::size_t>(mode)];
}

// The window in screen points under Windows and X11 too (window_size.h), centred on its screen.
void fit_display_scale(spdlog::logger& log, SDL_Window* window, const ScreenOptions& options) {
  const int width = options.width;
  const int height = options.height;
  const float density = SDL_GetWindowPixelDensity(window);
  float scale = SDL_GetWindowDisplayScale(window);
  if (options.interface_size)
    scale = default_window_scale(scale, interface_scale(window, *options.interface_size));
  if (!(density > 0.0F) || !(scale > 0.0F)) return;
  const SDL_DisplayID display = SDL_GetDisplayForWindow(window);
  SDL_Rect usable{};
  if (display == 0 || !SDL_GetDisplayUsableBounds(display, &usable)) usable = SDL_Rect{};
  WindowSize size = window_size_for(width, height, scale / density, usable.w, usable.h);
  if (options.interface_size) size = default_window_fit(size, usable.w, usable.h);
  if (size.width == width && size.height == height) return;
  if (!SDL_SetWindowSize(window, size.width, size.height)) return;
  SDL_SetWindowPosition(window, static_cast<int>(SDL_WINDOWPOS_CENTERED_DISPLAY(display)),
                        static_cast<int>(SDL_WINDOWPOS_CENTERED_DISPLAY(display)));
  log.info("window {} × {}: scale {:.0f} %", size.width, size.height, scale / density * 100.0F);
}

// The same message repeated endlessly (an acquisition that fails at each round) is written once, then its
// count every kRepeatSummaryUs or at the next message, rather than a thousand lines per second in the log.
constexpr std::int64_t kRepeatSummaryUs = 10'000'000;
struct RepeatedLog {
  std::mutex mutex;
  std::string last;
  std::int64_t repeats = 0;
  std::int64_t since_us = 0;
};

RepeatedLog& repeated_log() {
  static RepeatedLog repeated;
  return repeated;
}

// The count still pending when the screen closes: a message repeated until then would otherwise be written
// once, without its number.
void flush_repeated_log(spdlog::logger& log) {
  RepeatedLog& repeated = repeated_log();
  const std::scoped_lock lock(repeated.mutex);
  if (repeated.repeats > 0)
    log.warn("libplacebo: previous message repeated {} times in {} s", repeated.repeats,
             (host_now_us() - repeated.since_us) / 1'000'000);
  repeated.last.clear();
  repeated.repeats = 0;
}

void placebo_log(void* priv, pl_log_level level, const char* message) {
  if (level > PL_LOG_WARN) return;
  auto* log = static_cast<spdlog::logger*>(priv);
  RepeatedLog& repeated = repeated_log();
  {
    const std::scoped_lock lock(repeated.mutex);
    const std::int64_t now = host_now_us();
    if (repeated.last == message && now - repeated.since_us < kRepeatSummaryUs) {
      ++repeated.repeats;
      return;
    }
    if (repeated.repeats > 0)
      log->warn("libplacebo: previous message repeated {} times in {} s", repeated.repeats,
                (now - repeated.since_us) / 1'000'000);
    repeated.last = message;
    repeated.repeats = 0;
    repeated.since_us = now;
  }
  if (level <= PL_LOG_ERR) {
    log->error("libplacebo: {}", message);
  } else {
    log->warn("libplacebo: {}", message);
  }
}

// --- Device queues and features ---

// libplacebo's queues are locked through its functions: the Vulkan backend, which adopts the device, submits
// under this lock when it has no queue of its own (engine_queue).
void lock_placebo_queue(void* context, std::uint32_t family, std::uint32_t index) {
  const auto vk = static_cast<pl_vulkan>(context);
  vk->lock_queue(vk, family, index);
}
void unlock_placebo_queue(void* context, std::uint32_t family, std::uint32_t index) {
  const auto vk = static_cast<pl_vulkan>(context);
  vk->unlock_queue(vk, family, index);
}

// A Vulkan queue executes its submissions in order: on the display queue, each frame would wait behind the
// engines' passes, and behind each network of a runtime (a wait on the timeline the host signals at the end
// of the computation, which Mesa drivers hold even on the host). libplacebo creates all the queues of its
// families and only uses the first of each (queue_count = 1, its default): the backend takes the second of
// its graphics family, otherwise of its compute family, which the GPU schedules next to the display
// (preemption, time slices). Graphics first: on NVIDIA (RTX 4070 Ti, driver 620.85.02, [.queues_bench]), the
// same network on the second queue of the compute family costs 29 % (DistilDRBA, 0.957 → 1.233 ms) to 49 %
// (RIFE 4.25, 3.252 → 4.846 ms) more than on the first or on the second of the graphics family. Elsewhere
// (RADV, ANV, AMD and Intel drivers) the graphics family has only one queue: the backend takes the compute
// family, which libplacebo must then count among its pools to share its images with it (engine_queue.h,
// create_device). Under MoltenVK, one queue per family, each a Metal command queue, all general: libplacebo
// creates them all (extra_queues) and the backend takes another family; a ring slot passes from one to the
// other without an ownership transfer, without effect under MoltenVK.
#ifdef __APPLE__
constexpr VkQueueFlags kBackendQueueFlags = VK_QUEUE_COMPUTE_BIT;
#else
constexpr VkQueueFlags kBackendQueueFlags = 0;
#endif

// The queues requested from libplacebo: one queue per family for it, the video families for FFmpeg, and all
// the compute ones for the engines. Without async compute, its compute passes stay on its graphics queue. On
// the compute family, they ran next to the networks and slowed them down by half under the grade, like the
// networks themselves placed on that family (RTX 4070 Ti, driver 620.85.02, Vulkan playback of TemporalFix,
// SPAN and RIFE 4.25: TemporalFix 12.2 → 8.5 ms per window, 35 → 104 fps in motion, and 116 → 117 fps without
// a grade). The compute families stay created: the engines run there when the graphics family has only one
// queue (AMD and Intel drivers), and async compute is then turned on (create_device).
void set_placebo_queues(pl_vulkan_params& params) {
  params.extra_queues = kVideoQueueFlags | kBackendQueueFlags | VK_QUEUE_COMPUTE_BIT;
  params.queue_count = static_cast<int>(kPlaceboQueues);  // the next queue stays with the engines
  params.async_compute = false;
}

// The adapter's LUID (VkPhysicalDeviceIDProperties), which D3D11VA finds through DXGI to decode on the
// rendering GPU; nothing outside Windows, or if the driver does not give it.
std::optional<DeviceLuid> device_luid(pl_vulkan vk) {
#if defined(_WIN32)
  const auto get_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
      vk->get_proc_addr(vk->instance, "vkGetPhysicalDeviceProperties2"));
  if (get_properties == nullptr) return std::nullopt;
  VkPhysicalDeviceIDProperties ids{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
  VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                         .pNext = &ids};
  get_properties(vk->phys_device, &properties);
  if (ids.deviceLUIDValid == VK_FALSE) return std::nullopt;
  DeviceLuid luid{};
  std::copy_n(ids.deviceLUID, luid.size(), luid.begin());
  return luid;
#else
  static_cast<void>(vk);
  return std::nullopt;
#endif
}

// The queue families of libplacebo's device.
std::vector<VkQueueFamilyProperties> queue_families(pl_vulkan vk) {
  const auto get_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      vk->get_proc_addr(vk->instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  if (get_families == nullptr) return {};
  std::uint32_t count = 0;
  get_families(vk->phys_device, &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  get_families(vk->phys_device, &count, families.data());
  return families;
}

EngineQueueChoice engine_queue(pl_vulkan vk) {
  const auto graphics = static_cast<std::uint32_t>(vk->queue_graphics.index);
  const std::vector<VkQueueFamilyProperties> families = queue_families(vk);
  if (families.empty()) return EngineQueueChoice{.family = graphics, .index = 0};
  return choose_engine_queue(families, graphics, static_cast<std::uint32_t>(vk->queue_transfer.index),
                             kBackendQueueFlags);
}

// Engines on the compute family write images that libplacebo only shares with its pools (engine_queue.h):
// the compute family must be one of them.
bool engines_outside_pools(pl_vulkan vk) {
  const auto graphics = static_cast<std::uint32_t>(vk->queue_graphics.index);
  const std::vector<VkQueueFamilyProperties> families = queue_families(vk);
  return !families.empty() && needs_compute_pool(engine_queue(vk), families, graphics);
}

// The device's UUID, to create the same device again.
std::optional<std::array<std::uint8_t, VK_UUID_SIZE>> device_uuid(pl_vulkan vk) {
  const auto get_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
      vk->get_proc_addr(vk->instance, "vkGetPhysicalDeviceProperties2"));
  if (get_properties == nullptr) return std::nullopt;
  VkPhysicalDeviceIDProperties ids{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
  VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                         .pNext = &ids};
  get_properties(vk->phys_device, &properties);
  std::array<std::uint8_t, VK_UUID_SIZE> uuid{};
  std::copy_n(ids.deviceUUID, uuid.size(), uuid.begin());
  return uuid;
}

// libplacebo's device as gpu/backend.h describes it: a Vulkan backend adopts it instead of creating another
// one, and so reads the ring's images without exporting them. The lock only on a shared queue: on its own,
// the backend submits alone (nobody else touches it, FFmpeg only receives libplacebo's queues).
VulkanDevice vulkan_description(pl_vulkan vk) {
  const EngineQueueChoice engines = engine_queue(vk);
  VulkanDevice d{.instance = vk->instance,
                 .physical_device = vk->phys_device,
                 .device = vk->device,
                 .get_instance_proc_addr = reinterpret_cast<VoidFunction>(vk->get_proc_addr),
                 .api_version = vk->api_version,
                 .enabled_features = vk->features,
                 .graphics = {.family = static_cast<std::uint32_t>(vk->queue_graphics.index), .index = 0},
                 .compute = {.family = engines.family, .index = engines.index}};
  // The queues following the backend's, created by libplacebo (the whole family) and that it does not use:
  // extra compute lanes (at most two), only outside a shared queue. Counted on the family, not on
  // pl_vulkan_queue::count, which only counts libplacebo's pool. FFmpeg only receives queue 0 of libplacebo's
  // families (vulkan_share.cpp): these queues are free.
  if (!engines.shared) d.compute_lanes = backend_lanes(engines.family_queues, d.compute.index);
  if (engines.shared) {
    d.lock_queue = lock_placebo_queue;
    d.unlock_queue = unlock_placebo_queue;
    d.queue_context = const_cast<pl_vulkan_t*>(vk);
  }
  for (int i = 0; i < vk->num_extensions; ++i) d.device_extensions.emplace_back(vk->extensions[i]);
  return d;
}

// What the Vulkan backend asks of the device it adopts (float16 tensors, cooperative matrices and paired
// float16 products for cards without matrices) and what FFmpeg expects of the same device for Vulkan
// Video (video maintenance 1 and 2), enabled by libplacebo only where the driver offers it.
struct ComputeFeatures {
  VkPhysicalDeviceVideoMaintenance2FeaturesKHR video2{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_2_FEATURES_KHR,
      .videoMaintenance2 = VK_TRUE};
  VkPhysicalDeviceVideoMaintenance1FeaturesKHR video1{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_1_FEATURES_KHR,
      .pNext = &video2,
      .videoMaintenance1 = VK_TRUE};
  // net_conv_tiled_dot2_f16 (Target::f16_dot2): v_dot2_f32_f16 of RDNA 2 and later.
  VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE mixed_dot{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE,
      .pNext = &video1,
      .shaderMixedFloatDotProductFloat16AccFloat32 = VK_TRUE};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
      .pNext = &mixed_dot,
      .cooperativeMatrix = VK_TRUE};
  VkPhysicalDeviceVulkan13Features v13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                                       .pNext = &matrix,
                                       .subgroupSizeControl = VK_TRUE,
                                       .computeFullSubgroups = VK_TRUE};
  VkPhysicalDeviceVulkan12Features v12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                       .pNext = &v13,
                                       .shaderFloat16 = VK_TRUE,
                                       .shaderInt8 = VK_TRUE,
                                       .bufferDeviceAddress = VK_TRUE,
                                       .vulkanMemoryModel = VK_TRUE};
  VkPhysicalDeviceVulkan11Features v11{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                                       .pNext = &v12,
                                       .storageBuffer16BitAccess = VK_TRUE};
  VkPhysicalDeviceFeatures2 features{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v11};

  // The kernels that reach their buffers by address (bufferDeviceAddress) count in 64-bit integers.
  ComputeFeatures() { features.features.shaderInt16 = features.features.shaderInt64 = VK_TRUE; }
  ComputeFeatures(const ComputeFeatures&) = delete;
  ComputeFeatures& operator=(const ComputeFeatures&) = delete;
  ComputeFeatures(ComputeFeatures&&) = delete;
  ComputeFeatures& operator=(ComputeFeatures&&) = delete;
  ~ComputeFeatures() = default;
};

// The extensions requested if the device has them: the Vulkan backend's, then Vulkan Video, so that FFmpeg
// decodes and encodes on this device (vulkan_share.h); its video queues are created in addition
// (extra_queues).
constexpr std::array<const char*, 15> kOptionalExtensions{
    VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME,
    VK_EXT_MEMORY_BUDGET_EXTENSION_NAME,      VK_KHR_VIDEO_QUEUE_EXTENSION_NAME,
    VK_KHR_VIDEO_DECODE_QUEUE_EXTENSION_NAME, VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME,
    VK_KHR_VIDEO_DECODE_H265_EXTENSION_NAME,  VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME,
    VK_KHR_VIDEO_DECODE_VP9_EXTENSION_NAME,   VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME,
    VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME,  VK_KHR_VIDEO_ENCODE_H265_EXTENSION_NAME,
    VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME,   VK_KHR_VIDEO_MAINTENANCE_1_EXTENSION_NAME,
    VK_KHR_VIDEO_MAINTENANCE_2_EXTENSION_NAME};

// --- Choosing the card ---

// On a machine with several cards (RTX laptop + iGPU: Optimus, PRIME), libplacebo takes the first one the
// system gives it, often the iGPU, and CUDA then refuses the card. Without a requested card, preferred_card
// names the one to take. Nothing if it cannot present: pl_vulkan_create fails and the automatic choice takes
// over.
std::string preferred_device_name(pl_vk_inst inst) {
  const auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
      inst->get_proc_addr(inst->instance, "vkEnumeratePhysicalDevices"));
  const auto properties_of = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      inst->get_proc_addr(inst->instance, "vkGetPhysicalDeviceProperties"));
  if (enumerate == nullptr || properties_of == nullptr) return {};
  std::uint32_t count = 0;
  if (enumerate(inst->instance, &count, nullptr) != VK_SUCCESS || count < 2) return {};
  std::vector<VkPhysicalDevice> devices(count);
  if (enumerate(inst->instance, &count, devices.data()) != VK_SUCCESS) return {};
  // A software device (lavapipe, installed next to a single RTX) is not a second card, as in device_names.
  std::vector<GpuFacts> cards;
  for (VkPhysicalDevice device : devices) {
    VkPhysicalDeviceProperties properties{};
    properties_of(device, &properties);
    if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
    cards.push_back({.name = properties.deviceName,
                     .vendor = vendor_from_pci(properties.vendorID),
                     .integrated = properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU});
  }
  return preferred_card(cards);
}

// The card to request from libplacebo: the options', otherwise the preferred one (null: automatic choice).
// Its name stays in the Impl, alive until pl_vulkan_create.
template <class ScreenImpl>  // PlaceboScreen::Impl is private: the template avoids naming it
const char* pick_device(const ScreenOptions& options, ScreenImpl& impl) {
  if (!options.device_name.empty()) return options.device_name.c_str();
  if (options.allow_software) return nullptr;
  impl.device_choice = preferred_device_name(impl.inst);
  if (impl.device_choice.empty()) return nullptr;
  impl.channel->info("several cards: \"{}\" is preferred", impl.device_choice);
  return impl.device_choice.c_str();
}

// The device chosen and created, before anything is made on it: when the engines go to the compute family
// (a graphics family of one queue: AMD, Intel), the same device again with async compute, so that the
// compute family is one of libplacebo's pools and its images are shared with it (engine_queue.h). Its own
// compute passes then go to queue 0 of that family, the engines keep the next one. Refused that way, the
// device is created again without async compute. False: the device could not be created again at all.
template <class ScreenImpl>  // PlaceboScreen::Impl is private: the template avoids naming it
bool share_with_engines(ScreenImpl& impl, pl_vulkan_params& params) {
  if (params.async_compute || !engines_outside_pools(impl.vk)) return true;
  const auto uuid = device_uuid(impl.vk);
  if (!uuid) {
    impl.channel->warn("engines on the compute family, device without a UUID: async compute stays off");
    return true;
  }
  impl.channel->info("engines on the compute family: device created again with async compute");
  pl_vulkan_destroy(&impl.vk);
  params.async_compute = true;
  params.device_name = nullptr;
  std::copy(uuid->begin(), uuid->end(), std::begin(params.device_uuid));
  impl.vk = pl_vulkan_create(impl.log, &params);
  if (impl.vk != nullptr) return true;
  // Refused with async compute (functions, memory): the same device without it, the engines then take the
  // shared queue under its lock (engine_queue.h), rather than no screen at all.
  impl.channel->warn("device refused with async compute: created again without it");
  params.async_compute = false;
  impl.vk = pl_vulkan_create(impl.log, &params);
  return impl.vk != nullptr;
}

// The device: the requested card, otherwise libplacebo's choice, then shared with the engines.
template <class ScreenImpl>  // PlaceboScreen::Impl is private: the template avoids naming it
std::expected<void, Refusal> create_device(ScreenImpl& impl, pl_vulkan_params& params) {
  impl.vk = pl_vulkan_create(impl.log, &params);
  if (impl.vk == nullptr && params.device_name != nullptr) {
    // The chosen card is no longer there (eGPU unplugged, driver changed): libplacebo chooses.
    impl.channel->warn("card \"{}\" not found: automatic choice", params.device_name);
    params.device_name = nullptr;
    impl.vk = pl_vulkan_create(impl.log, &params);
  }
  if (impl.vk == nullptr) return refuse(RefusalCode::DeviceMismatch, "pl_vulkan_create: no suitable device");
  if (!share_with_engines(impl, params))
    return refuse(RefusalCode::DeviceMismatch, "pl_vulkan_create with async compute failed");
  return {};
}

// --- Matrix tiles ---

// The 16 × 16 × 16 float16 tile with float sums, per subgroup, that VK_KHR_cooperative_matrix offers: the
// test of the Vulkan backend (device/profile.cpp, offers_tile), read on the physical device.
bool offers_matrix_tile16(pl_vulkan vk) {
  const auto extensions = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
      vk->get_proc_addr(vk->instance, "vkEnumerateDeviceExtensionProperties"));
  std::uint32_t count = 0;
  if (extensions == nullptr || extensions(vk->phys_device, nullptr, &count, nullptr) != VK_SUCCESS)
    return false;
  std::vector<VkExtensionProperties> list(count);
  if (extensions(vk->phys_device, nullptr, &count, list.data()) != VK_SUCCESS) return false;
  if (std::ranges::none_of(list, [](const VkExtensionProperties& e) {
        return std::string_view(e.extensionName) == VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
      }))
    return false;
  const auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
      vk->get_proc_addr(vk->instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
  std::uint32_t tiles = 0;
  if (query == nullptr || query(vk->phys_device, &tiles, nullptr) != VK_SUCCESS || tiles == 0) return false;
  std::vector<VkCooperativeMatrixPropertiesKHR> properties(
      tiles, VkCooperativeMatrixPropertiesKHR{.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
  if (query(vk->phys_device, &tiles, properties.data()) != VK_SUCCESS) return false;
  return std::ranges::any_of(properties, [](const VkCooperativeMatrixPropertiesKHR& p) {
    return p.MSize == 16 && p.NSize == 16 && p.KSize == 16 && p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
           p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
           p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.scope == VK_SCOPE_SUBGROUP_KHR;
  });
}

// --- Presentation guard ---

// present-stall.txt, next to the shader cache: a file of this machine, which can be lost without harm (the
// guard rewrites it at the next stall).
std::filesystem::path present_stall_file(const std::filesystem::path& shader_cache) {
  return shader_cache.parent_path() / "present-stall.txt";
}

// present-stall.txt (present_watch.h): the presentation feedback request, or open when this feedback froze
// the window on this machine; stalled receives the file's card and driver.
PresentWanted present_after_stall(const ScreenOptions& options, std::string& stalled) {
  if (options.present == PresentWanted::Open || options.shader_cache.empty()) return options.present;
  stalled = read_present_stall(present_stall_file(options.shader_cache));
  return stalled.empty() ? options.present : PresentWanted::Open;
}

// The guard of the swapchain calls, which only notes a stall with a presentation feedback to turn off; the
// file of a past stall removed when the card or the driver have changed (feedback is retried at the next
// launch).
template <class ScreenImpl>  // PlaceboScreen::Impl is private: the template avoids naming it
void watch_presentation(ScreenImpl& impl, const ScreenOptions& options, const std::string& stalled) {
  const auto properties_of = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      impl.vk->get_proc_addr(impl.vk->instance, "vkGetPhysicalDeviceProperties"));
  if (properties_of == nullptr || options.shader_cache.empty()) return;
  const std::filesystem::path file = present_stall_file(options.shader_cache);
  VkPhysicalDeviceProperties properties{};
  properties_of(impl.vk->phys_device, &properties);
  const std::string key = present_stall_key(properties.deviceName, properties.driverVersion);
  if (stalled == key) {
    impl.channel->warn(
        "presentation: without presentation feedback, it froze the window with {} (remove {} to "
        "try again)",
        key, core::to_utf8(file.filename()));
  } else if (!stalled.empty()) {
    std::error_code error;
    std::filesystem::remove(file, error);
    impl.channel->info(
        "presentation: card or driver changed since the freeze ({} → {}), presentation feedback retried "
        "at next launch",
        stalled, key);
  }
  const char* const driver = SDL_GetCurrentVideoDriver();
  const bool wayland = driver != nullptr && std::string_view(driver) == "wayland";
  const auto limit =
      stall_limit(impl.present_level, wayland, properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
  if (!limit) return;
  const bool feedback = impl.present_level != PresentLevel::Open;
  impl.present_watch =
      std::make_unique<PresentWatch>(feedback ? file : std::filesystem::path(), key, !options.hidden, *limit);
}

void override_swapchain_depth(pl_vulkan_swapchain_params& sw_params, spdlog::logger& log) {
  // A/B bench: fixes the minimum image count to compare only the two depths.
  if (const char* setting = std::getenv("KIRARI_AB_SWAP_DEPTH"); setting != nullptr) {  // env: bench
    if (const std::string_view depth(setting); depth == "2" || depth == "3") {
      sw_params.swapchain_depth = depth == "3" ? 3 : 2;
      sw_params.min_images = std::max(sw_params.min_images, 4);
      log.info("swapchain bench: depth {}, {} images minimum", sw_params.swapchain_depth,
               sw_params.min_images);
    }
  }
}

// The swapchain's parameters: the shape and flags of the presentation feedback level, the --swap-mode mode. A
// suboptimal swapchain stays in place: the player rebuilds it when the size changes, or when the state lasts
// (present_level.h, suboptimal_settled), instead of a recreation at each frame that reports it.
template <class ScreenImpl>  // PlaceboScreen::Impl is private: the template avoids naming it
pl_vulkan_swapchain_params swapchain_params(const ScreenImpl& impl, SwapMode mode, PresentWanted present) {
  const SwapchainShape shape = swapchain_shape(impl.present_level, present);
  pl_vulkan_swapchain_params params{};
  params.surface = impl.surface;
  params.present_mode = vk_present_mode(mode, *impl.channel);
  params.swapchain_depth = shape.depth > 0 ? shape.depth : kSwapchainDepth;
  params.min_images = shape.min_images;
  override_swapchain_depth(params, *impl.channel);
  params.present_flags = present_flags(impl.present_level, impl.present_caps);
  params.allow_suboptimal = true;
  return params;
}

// --- Device description ---

// Which driver, in its own words; empty before Vulkan 1.2.
VkPhysicalDeviceDriverProperties driver_properties(pl_vulkan vk) {
  VkPhysicalDeviceDriverProperties driver{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  if (const auto properties_of = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
          vk->get_proc_addr(vk->instance, "vkGetPhysicalDeviceProperties2"));
      properties_of != nullptr) {
    VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                           .pNext = &driver};
    properties_of(vk->phys_device, &properties);
  }
  return driver;
}

GpuDevice describe_device(pl_vulkan vk, const VulkanDevice& description) {
  GpuDevice device{.api = GpuApi::Vulkan, .name = "Vulkan (libplacebo)"};
  for (std::size_t i = 0; i < device.uuid.size(); ++i) device.uuid[i] = vk->gpu->uuid[i];
  device.vulkan = description;
  device.luid = device_luid(vk);
  // The vendor is deduced from the vendorID, never from the name: without it, NVML telemetry, the driver
  // warning and the decoder choice see an unknown vendor.
  if (const auto properties_of = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
          vk->get_proc_addr(vk->instance, "vkGetPhysicalDeviceProperties"));
      properties_of != nullptr) {
    VkPhysicalDeviceProperties properties{};
    properties_of(vk->phys_device, &properties);
    device.pci_vendor = properties.vendorID;
    device.pci_device = properties.deviceID;
    device.name = properties.deviceName;
    const VkPhysicalDeviceDriverProperties driver = driver_properties(vk);
    if (device.vendor() == GpuVendor::Nvidia && driver.driverID != VK_DRIVER_ID_MESA_NVK) {
      // NVIDIA encodes its version as 10.8.8.6: "615.78.08".
      const std::uint32_t v = properties.driverVersion;
      device.driver_version = std::format("{}.{}.{:02}", v >> 22, (v >> 14) & 0xFF, (v >> 6) & 0xFF);
    } else {
      device.driver_version = driver.driverInfo;  // "Mesa 25.1.4"
    }
  }
  return device;
}

}  // namespace

namespace {
// --- Closing ---

// A pass's GPU profile at closing: median and p95 in linear time (fully sorting reservoirs of 2^20 samples
// would weigh on the closing time, under the 60 s guard).
void log_gpu_profile(spdlog::logger& channel, std::string_view what,
                     core::SampleReservoir<std::uint32_t>& samples) {
  if (samples.empty()) return;
  std::vector<std::uint32_t>& kept = samples.kept();
  const auto at = [&](double q) {
    const auto nth = kept.begin() + static_cast<std::ptrdiff_t>(q * static_cast<double>(kept.size() - 1));
    std::ranges::nth_element(kept, nth);
    return *nth;
  };
  const std::uint32_t median = at(0.5);
  const std::uint32_t p95 = at(0.95);
  channel.info("GPU profile · {}: median {:.2f} ms, p95 {:.2f} ms ({} frames, percentiles over {})", what,
               median / 1000.0, p95 / 1000.0, samples.seen(), kept.size());
}

// Tearing down a healthy driver takes seconds (CUDA engines included); beyond that, it will not finish.
constexpr std::chrono::seconds kCloseLimit{60};

// The optional extensions requested from libplacebo, those of the presentation feedback included. Under
// KIRARI_AB_VK_PIPELINE_STATS (tool, gpu/vulkan/compute/context_create.cpp), the compiler statistics of each
// backend pipeline too, in the log: statistics, chained before features, must live until the device is
// created.
std::vector<const char*> optional_extensions(
    PresentWanted present, VkPhysicalDeviceFeatures2& features,
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR& statistics) {
  std::vector<const char*> extensions(kOptionalExtensions.begin(), kOptionalExtensions.end());
  for (const char* extension : present_extensions(present)) extensions.push_back(extension);
  if (std::getenv("KIRARI_AB_VK_PIPELINE_STATS") == nullptr) return extensions;  // env: bench
  statistics = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
                .pNext = features.pNext,
                .pipelineExecutableInfo = VK_TRUE};
  features.pNext = &statistics;
  extensions.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
  return extensions;
}
}  // namespace

PlaceboScreen::Impl::~Impl() {
  // Closing: the window is hidden first and the compositor waited for (SDL_SyncWindow), before the GPU
  // teardown, which can last (NVIDIA driver, CUDA engines). Under Wayland, a window the process still holds
  // during this teardown stays displayed with its last buffer (outlines, shadow of client-side decorations);
  // hidden first, it disappears at once. The teardown time is in the log.
  const auto closing_since = std::chrono::steady_clock::now();
  if (window != nullptr) {
    SDL_HideWindow(window);
    SDL_SyncWindow(window);
  }
  // This whole teardown waits for the GPU without a timeout. On a stuck GPU, the player exits instead of
  // staying without a window forever; the log says why.
  const CloseWatch stuck(kCloseLimit, [] {
    exit_stuck(
        std::format("screen closing blocked for {} s, the GPU no longer answers", kCloseLimit.count()));
  });
  // The write watcher waits on a device semaphore: stopped before everything else, whatever the path that
  // closes the screen (early exit, exception), never after pl_vulkan_destroy.
  ring.set_watcher(nullptr);
  watcher.reset();
  if (vk != nullptr) pl_gpu_finish(vk->gpu);
  for (pl_tex& tex : offscreen_tex)
    if (tex != nullptr) pl_tex_destroy(vk->gpu, &tex);
  if (composed != nullptr) pl_tex_destroy(vk->gpu, &composed);
  share.reset();  // before the device it lends
  log_gpu_profile(*channel, "HDR grade", grade_gpu_us);
  for (const PassTime& pass : grade_passes)
    channel->info("GPU profile · HDR grade · {}: mean {:.3f} ms ({} passes)", pass.what,
                  static_cast<double>(pass.ns) / 1e6 / static_cast<double>(pass.count), pass.count);
  log_gpu_profile(*channel, "Anime4K", anime4k_gpu_us);
  if (resizes > 0 || recreations > 1 || slow_presents > 0)
    channel->info(
        "swapchain: {} resizes ({} at the same size, suboptimal), {:.1f} ms on average, {:.1f} ms "
        "at most; {} creations in all; {} presentations over {} ms",
        resizes, suboptimal_rebuilds, static_cast<double>(resize_total_us) / 1000.0 / std::max(resizes, 1),
        static_cast<double>(resize_max_us) / 1000.0, recreations, slow_presents, kSlowPresentUs / 1000);
  if (recompositions + reuses > 0)
    channel->info("kept composition: {} recompositions, {} copies without recomposition", recompositions,
                  reuses);
  if (film_grain && film_grain->applied() + film_grain->failed() > 0)
    channel->info("AV1 grain: {} frames grained at display, {} failures", film_grain->applied(),
                  film_grain->failed());
  ui.reset();
  grade.reset();
  anime4k.reset();
  film_grain.reset();  // its grain textures go before the GPU
  ramp_grade.reset();
  pl_renderer_destroy(&ramp_renderer);
  osd.reset();
  overlays.reset();
  ring.clear(vk != nullptr ? vk->gpu : nullptr);
  pl_renderer_destroy(&renderer);
  save_shader_cache();
  feedback.reset();
  pl_swapchain_destroy(&swapchain);
  pl_vulkan_destroy(&vk);
  if (surface != VK_NULL_HANDLE) SDL_Vulkan_DestroySurface(inst->instance, surface, nullptr);
  pl_vk_inst_destroy(&inst);
  pl_log_destroy(&log);
  if (channel) flush_repeated_log(*channel);
  if (window != nullptr) SDL_DestroyWindow(window);
  // The surface's destruction goes to the compositor before the process hands over to SDL_Quit.
  SDL_PumpEvents();
  channel->info("closing: {} ms", std::chrono::duration_cast<std::chrono::milliseconds>(
                                      std::chrono::steady_clock::now() - closing_since)
                                      .count());
}

// --- Opening ---

// NOLINTNEXTLINE(readability-function-size)
std::expected<std::unique_ptr<PlaceboScreen>, Refusal> PlaceboScreen::open(const ScreenOptions& options) {
  auto impl = std::make_unique<Impl>();
  impl->channel = log_channel("app");
#ifdef __APPLE__
  // .app bundle: the Vulkan loader is in Contents/Frameworks, where dlopen does not look for a bare name; SDL
  // receives it by its path (SDL_GetBasePath returns Contents/Resources).
  if (const char* base = SDL_GetBasePath(); base != nullptr) {
    const std::filesystem::path loader =
        std::filesystem::path(base) / ".." / "Frameworks" / "libvulkan.1.dylib";
    std::error_code missing;
    if (std::filesystem::exists(loader, missing)) (void)SDL_Vulkan_LoadLibrary(loader.string().c_str());
  }
#endif
  SDL_WindowFlags flags = SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
  if (options.fullscreen) flags |= SDL_WINDOW_FULLSCREEN;
  // Silent runs: a tiny window, without a border or focus. A hidden window (SDL_WINDOW_HIDDEN) no longer
  // receives the compositor's refresh callbacks: its presentations drop to ~20 per second, which distorts any
  // measurement.
  if (options.hidden) flags |= SDL_WINDOW_BORDERLESS | SDL_WINDOW_NOT_FOCUSABLE | SDL_WINDOW_UTILITY;
  // Offscreen: nothing is ever presented, the window (which carries the Vulkan surface) stays hidden.
  if (options.offscreen) flags = (flags & ~SDL_WINDOW_FULLSCREEN) | SDL_WINDOW_HIDDEN;
#ifdef _WIN32
  // Windows shows the window as soon as it is created: it would stay empty during Vulkan's opening (one to
  // two seconds), then show, after the desktop scaling (fit_display_scale), the old image in a corner. It
  // stays hidden until the swapchain has its size, at the end of the opening.
  const bool show_when_ready = !options.offscreen && !options.hidden;
  if (show_when_ready) flags |= SDL_WINDOW_HIDDEN;
#endif
  impl->window = SDL_CreateWindow(options.title.c_str(), options.width, options.height, flags);
  if (impl->window == nullptr) {
    return refuse(RefusalCode::LibraryUnavailable, std::format("SDL_CreateWindow: {}", SDL_GetError()));
  }
  impl->offscreen = options.offscreen;
  impl->hdr_allowed = !options.sdr;
  impl->kde_sdr_nits = options.kde_sdr_nits;
  impl->kde_sdr_auto = options.kde_sdr_auto;
  impl->offscreen_size = {options.offscreen_width, options.offscreen_height};
  if (const double hz = display_refresh_hz(impl->window); hz > 1.0)
    impl->period_us = static_cast<std::int64_t>(1e6 / hz);
  if (!options.fullscreen) fit_display_scale(*impl->channel, impl->window, options);

  pl_log_params log_params{};
  log_params.log_cb = placebo_log;
  log_params.log_priv = impl->channel.get();
  log_params.log_level = PL_LOG_WARN;
  impl->log = pl_log_create(PL_API_VER, &log_params);

  Uint32 count = 0;
  const char* const* sdl_extensions = SDL_Vulkan_GetInstanceExtensions(&count);
  if (sdl_extensions == nullptr) {
    return refuse(RefusalCode::LibraryUnavailable,
                  std::format("SDL_Vulkan_GetInstanceExtensions: {}", SDL_GetError()));
  }
  // The Vulkan loader SDL opened for the window: libplacebo is not always linked to the loader (the Windows
  // vcpkg port builds it without, -Dvk-proc-addr=disabled), and the Mac loads its own by its path, above.
  const auto get_proc_addr =
      reinterpret_cast<PFN_vkGetInstanceProcAddr>(SDL_Vulkan_GetVkGetInstanceProcAddr());
  if (get_proc_addr == nullptr) {
    return refuse(RefusalCode::LibraryUnavailable,
                  std::format("SDL_Vulkan_GetVkGetInstanceProcAddr: {}", SDL_GetError()));
  }
  pl_vk_inst_params inst_params{};
  inst_params.get_proc_addr = get_proc_addr;
  inst_params.extensions = sdl_extensions;
  inst_params.num_extensions = static_cast<int>(count);
  impl->inst = pl_vk_inst_create(impl->log, &inst_params);
  if (impl->inst == nullptr) return refuse(RefusalCode::LibraryUnavailable, "pl_vk_inst_create failed");
  if (!SDL_Vulkan_CreateSurface(impl->window, impl->inst->instance, nullptr, &impl->surface)) {
    return refuse(RefusalCode::LibraryUnavailable,
                  std::format("SDL_Vulkan_CreateSurface: {}", SDL_GetError()));
  }

  pl_vulkan_params vk_params = pl_vulkan_default_params;
  vk_params.instance = impl->inst->instance;
  vk_params.get_proc_addr = impl->inst->get_proc_addr;
  vk_params.surface = impl->surface;
  vk_params.allow_software = options.allow_software;
  // present-stall.txt (present_watch.h): a presentation feedback that has already frozen the window here.
  std::string stalled;
  const PresentWanted present = present_after_stall(options, stalled);
  ComputeFeatures compute;
  // Presentation feedback: nothing more requested with --present=open.
  PresentFeatures present_features;
  if (present != PresentWanted::Open) compute.video2.pNext = present_features.head(nullptr);
  vk_params.features = &compute.features;
  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR statistics{};
  std::vector<const char*> extensions = optional_extensions(present, compute.features, statistics);
  vk_params.opt_extensions = extensions.data();
  vk_params.num_opt_extensions = static_cast<int>(extensions.size());
  set_placebo_queues(vk_params);
  vk_params.device_name = pick_device(options, *impl);
  if (auto created = create_device(*impl, vk_params); !created) return std::unexpected(created.error());
  const pl_gpu gpu = impl->vk->gpu;
  if (auto share = VulkanShare::create(impl->inst, impl->vk)) {
    impl->share = std::move(*share);
  } else {
    impl->channel->info("Vulkan device not shared with FFmpeg: {}; its frames will go through the host",
                        share.error().detail);
  }
  if ((gpu->export_caps.tex & kRingHandle) == 0 || (gpu->export_caps.sync & kRingHandle) == 0) {
    // Without export, the CUDA backend cannot import the ring; the Vulkan backend does without. The handle is
    // the system's (kRingHandle): under Windows, an NT HANDLE, never a descriptor.
    impl->channel->info("the device exports neither its images nor its semaphores ({}): ring without handles",
                        kRingHandle == PL_HANDLE_FD ? "fd" : "NT HANDLE");
  }

  // The presentation feedback level (present_level.h): with --present=open, the ordinary swapchain.
  impl->present_caps =
      present == PresentWanted::Open ? PresentCaps{} : read_present_caps(impl->vk, impl->surface);
  // wp_presentation (placebo_wayland.h), only if it can serve.
  std::unique_ptr<WaylandPresentation> wayland;
  if (wants_wayland(present)) wayland = WaylandPresentation::open(impl->window, impl->channel);
  impl->present_caps.wayland_presentation = wayland != nullptr;
  impl->present_level = choose_trial_level(impl->present_caps, present);
  if (present != PresentWanted::Open)
    log_present_level(*impl->channel, impl->present_level, impl->present_caps);
  const pl_vulkan_swapchain_params sw_params = swapchain_params(*impl, options.swap_mode, present);
  impl->swapchain = pl_vulkan_create_swapchain(impl->vk, &sw_params);
  if (impl->swapchain == nullptr)
    return refuse(RefusalCode::LibraryUnavailable, "pl_vulkan_create_swapchain failed");
  if (impl->present_level != PresentLevel::Open)
    impl->feedback = std::make_unique<PresentFeedback>(impl->vk, impl->present_level, impl->present_caps,
                                                       impl->channel, std::move(wayland));
  if (impl->feedback) impl->feedback->record_stamps(options.screen_stamps);  // <stats>.screen.tsv
  impl->hdr10_offered = surface_offers_hdr10(*impl->channel, impl->vk, impl->surface);
  impl->request_output(
      opening_hdr(options.hdr_mode, options.sdr, [&] { return content_peak_nits(impl->window); }));
  impl->open_shader_cache(options.shader_cache);
  impl->renderer = pl_renderer_create(impl->log, gpu);

  const VulkanDevice description = vulkan_description(impl->vk);
  impl->device = describe_device(impl->vk, description);
  watch_presentation(*impl, options, stalled);
  const QueueRef engines = description.compute;
  if (description.lock_queue == nullptr) {
    impl->channel->info("engines on their own queue (family {}, queue {}), beside the display",
                        engines.family, engines.index);
  } else {
    // Queue 0 of the compute family, which libplacebo also submits to (its compute passes, or the display
    // when that family is the graphics one): not necessarily the display queue.
    impl->channel->warn(
        "engines on queue 0 of family {}, shared with libplacebo (no free queue): its passes and the "
        "engines' wait for each other",
        engines.family);
  }
  auto osd = OsdText::create();
  if (!osd) return std::unexpected(std::move(osd.error()));
  impl->osd = std::move(*osd);
  impl->overlays = std::make_unique<Overlays>(gpu);
  impl->ui = std::make_unique<ImGuiLayer>(gpu, impl->log);
  if (auto grade = render::Grade::create(gpu)) {
    impl->grade.emplace(std::move(*grade));
  } else {
    impl->channel->warn("HDR grade unavailable: {}", grade.error().detail);
  }
  if (auto sharpen = render::Sharpen::create(gpu)) {
    impl->sharpen.emplace(std::move(*sharpen));
  } else {
    impl->channel->warn("sharpening unavailable: {}", sharpen.error().detail);
  }
  impl->source = pl_color_space_bt709;
#ifdef _WIN32
  if (show_when_ready) {
    int width = 0;
    int height = 0;
    SDL_GetWindowSizeInPixels(impl->window, &width, &height);
    // The size noted: the first acquisition does not resize again nor count a resize that did not happen.
    const OutputSize requested{.width = width, .height = height};
    if (width > 0 && height > 0 && pl_swapchain_resize(impl->swapchain, &width, &height))
      impl->swapchain_size = requested;
    SDL_ShowWindow(impl->window);
    SDL_RaiseWindow(impl->window);
  }
#endif
  return std::unique_ptr<PlaceboScreen>(new PlaceboScreen(std::move(impl)));
}

// --- What the device can do ---

int PlaceboScreen::swapchain_depth() const {
  const int depth = impl_->swapchain != nullptr ? pl_swapchain_latency(impl_->swapchain) : 0;
  return depth > 0 ? depth : kSwapchainDepth;
}

std::vector<std::string> PlaceboScreen::device_names() const {
  std::vector<std::string> names;
  const pl_vulkan vk = impl_->vk;
  const auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
      vk->get_proc_addr(vk->instance, "vkEnumeratePhysicalDevices"));
  const auto properties_of = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      vk->get_proc_addr(vk->instance, "vkGetPhysicalDeviceProperties"));
  if (enumerate == nullptr || properties_of == nullptr) return names;
  std::uint32_t count = 0;
  if (enumerate(vk->instance, &count, nullptr) != VK_SUCCESS) return names;
  std::vector<VkPhysicalDevice> devices(count);
  if (enumerate(vk->instance, &count, devices.data()) != VK_SUCCESS) return names;
  for (VkPhysicalDevice device : devices) {
    VkPhysicalDeviceProperties properties{};
    properties_of(device, &properties);
    if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;  // lavapipe is not a card
    names.emplace_back(properties.deviceName);
  }
  return names;
}

PlaceboScreen::DeviceFacts PlaceboScreen::device_facts() const {
  DeviceFacts facts;
  const pl_vulkan vk = impl_->vk;
  const auto properties_of = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      vk->get_proc_addr(vk->instance, "vkGetPhysicalDeviceProperties"));
  if (properties_of != nullptr) {
    VkPhysicalDeviceProperties properties{};
    properties_of(vk->phys_device, &properties);
    facts.name = properties.deviceName;
    facts.pci_vendor = properties.vendorID;
    facts.driver = std::to_string(properties.driverVersion);
    facts.integrated = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
  }
  facts.mesa_nvk = driver_properties(vk).driverID == VK_DRIVER_ID_MESA_NVK;
  const auto memory = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
      vk->get_proc_addr(vk->instance, "vkGetPhysicalDeviceMemoryProperties"));
  if (memory != nullptr) {
    VkPhysicalDeviceMemoryProperties properties{};
    memory(vk->phys_device, &properties);
    for (std::uint32_t i = 0; i < properties.memoryHeapCount; ++i) {
      const VkMemoryHeap& heap = properties.memoryHeaps[i];
      if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0U)
        facts.vram_bytes = std::max<std::uint64_t>(facts.vram_bytes, heap.size);
    }
    constexpr VkMemoryPropertyFlags kVisibleLocal =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    for (std::uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
      const VkMemoryType& type = properties.memoryTypes[i];
      if ((type.propertyFlags & kVisibleLocal) == kVisibleLocal)
        facts.host_visible_vram_bytes = std::max<std::uint64_t>(facts.host_visible_vram_bytes,
                                                                properties.memoryHeaps[type.heapIndex].size);
    }
  }
  facts.matrix_tile16 = offers_matrix_tile16(vk);
  return facts;
}

std::optional<std::pair<std::uint64_t, std::uint64_t>> PlaceboScreen::video_memory() const {
  const pl_vulkan vk = impl_->vk;
  const std::span<const char* const> enabled(vk->extensions, static_cast<std::size_t>(vk->num_extensions));
  const auto memory_of = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
      vk->get_proc_addr(vk->instance, "vkGetPhysicalDeviceMemoryProperties2"));
  if (memory_of == nullptr ||
      !std::ranges::contains(enabled, std::string_view(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME),
                             [](const char* name) { return std::string_view(name); }))
    return std::nullopt;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 memory{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                           .pNext = &budget};
  memory_of(vk->phys_device, &memory);
  const std::optional<gpu::HeapUse> use = gpu::heap_use(memory.memoryProperties, budget);
  return use ? std::optional(std::pair{use->used, use->total}) : std::nullopt;
}

}  // namespace kirari::app::play
