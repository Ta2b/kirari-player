#include "production_screen.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <SDL3/SDL.h>

#include "app/play/chain.h"
#include "app/play/frame_stats.h"
#include "app/play/settings.h"
#include "core/clock.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/sync.h"
#include "native_device.h"

namespace kirari::bake {
namespace {

namespace vk = gpu::vk;
using app::play::PlaceboScreen;
using app::play::PresentLevel;
using app::play::PresentWanted;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <typename T>
T checked(std::expected<T, Refusal> value) {
  if (!value) throw std::runtime_error(value.error().detail);
  if constexpr (!std::is_void_v<T>) return std::move(*value);
}

struct WaylandVideo {
  WaylandVideo() {
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) throw std::runtime_error(SDL_GetError());
    const char* driver = SDL_GetCurrentVideoDriver();
    if (driver && std::string_view(driver) == "wayland") return;
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
    throw std::runtime_error("SDL vidéo doit ouvrir la session Wayland");
  }
  ~WaylandVideo() { SDL_QuitSubSystem(SDL_INIT_VIDEO); }
};

std::vector<std::uint32_t> read_shader(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto size = input.tellg();
  require(size >= 20 && size <= 65536 && size % 4 == 0, "taille SPIR-V de copie au ring incorrecte");
  std::vector<std::uint32_t> words(static_cast<std::size_t>(size) / sizeof(words[0]));
  input.seekg(0);
  require(input.read(reinterpret_cast<char*>(words.data()), size) && words.front() == 0x07230203,
          "SPIR-V de copie au ring illisible");
  return words;
}

}  // namespace

vk::AdoptedDevice detail::borrowed_compute(const GpuDevice& device) {
  require(device.vulkan.has_value(), "le VkDevice de PlaceboScreen est absent");
  const auto& d = *device.vulkan;
  vk::AdoptedDevice adopted{
      .get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(d.get_instance_proc_addr),
      .instance = static_cast<VkInstance>(d.instance),
      .physical_device = static_cast<VkPhysicalDevice>(d.physical_device),
      .device = static_cast<VkDevice>(d.device),
      .api_version = d.api_version,
      .queue_family = d.compute.family,
      .queue_index = d.compute.index,
      .features = static_cast<const VkPhysicalDeviceFeatures2*>(d.enabled_features),
      .extensions = d.device_extensions};
  if (d.lock_queue && d.unlock_queue) {
    adopted.lock_queue = [lock = d.lock_queue, context = d.queue_context, q = d.compute] {
      lock(context, q.family, q.index);
    };
    adopted.unlock_queue = [unlock = d.unlock_queue, context = d.queue_context, q = d.compute] {
      unlock(context, q.family, q.index);
    };
  }
  return adopted;
}

namespace {

vk::TimelinePoint native(ProductionScreenProbe::ReadyPoint ready) {
  require(ready.semaphore != 0 && ready.value > 0, "point timeline RVB absent");
  return {reinterpret_cast<VkSemaphore>(ready.semaphore), ready.value};
}

double rate(std::int64_t first, std::int64_t last, std::uint64_t count) {
  return count > 1 && last > first ? 1e6 * static_cast<double>(count - 1) / static_cast<double>(last - first)
                                   : 0.0;
}

}  // namespace

struct ProductionScreenProbe::State {
  struct Slot {
    RingSlotDesc desc;
    VkImageView view = VK_NULL_HANDLE;
    std::uint64_t released = 0;
    std::unique_ptr<vk::Recording> read;
  };

  WaylandVideo video;
  std::unique_ptr<PlaceboScreen> screen;
  GpuDevice ncnn_device;
  std::atomic<std::uint64_t> ncnn_submits{0};
  std::unique_ptr<vk::VkContext> context;
  std::unique_ptr<vk::MemoryAllocator> memory;
  std::unique_ptr<vk::PipelineCache> pipelines;
  const vk::Pipeline* store = nullptr;
  std::optional<vk::TimelineSemaphore> done;
  std::optional<vk::TimelineSemaphore> joined;
  std::uint64_t join_value = 0;
  std::vector<Slot> slots;
  std::size_t next = 0;
  bool require_hdr = true;
  bool require_grade = false;
  app::play::FrameStats stats;
  std::int64_t first_submit = 0;
  std::int64_t first_visible = 0;
  std::int64_t last_visible = 0;
  std::uint64_t confirmations = 0;
  std::uint64_t last_feedback = 0;

  ~State() {
    if (!context) return;
    for (auto& slot : slots) {
      slot.read.reset();
      if (slot.view) context->fn().vkDestroyImageView(context->device(), slot.view, nullptr);
    }
    if (screen) screen->release_ring();
  }
};

ProductionScreenProbe::ProductionScreenProbe(const Options& options, const std::filesystem::path& ring_shader)
    : state_(std::make_unique<State>()) {
  auto& state = *state_;
  require(options.video_width > 0 && options.video_height > 0 && options.slot_count > 0 &&
              options.slot_count <= app::play::kMaxRingSlots && !options.screen.hidden &&
              !options.screen.offscreen && (!options.require_hdr || options.screen.hdr),
          "configuration de fenêtre Wayland ou dimensions du ring invalides");
  auto screen_options = options.screen;
  screen_options.present = PresentWanted::Wayland;
  state.screen = checked(PlaceboScreen::open(screen_options));
  state.ncnn_device = state.screen->device();
  require(state.ncnn_device.vulkan.has_value(), "description Vulkan de PlaceboScreen indisponible");
  auto& ncnn = *state.ncnn_device.vulkan;
  if (ncnn.families.empty()) {
    // PlaceboScreen expose la file moteur, sans fournir la liste des familles créées.
    // Décrire seulement les files dont l'indice de la file moteur garantit l'existence.
    const auto get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(ncnn.get_instance_proc_addr);
    const auto get_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        get_proc(static_cast<VkInstance>(ncnn.instance), "vkGetPhysicalDeviceQueueFamilyProperties"));
    require(get_families != nullptr, "liste des familles Vulkan indisponible");
    const auto physical = static_cast<VkPhysicalDevice>(ncnn.physical_device);
    std::uint32_t count = 0;
    get_families(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    get_families(physical, &count, families.data());
    require(ncnn.compute.family < count && ncnn.compute.index < families[ncnn.compute.family].queueCount,
            "file de calcul de PlaceboScreen hors des limites Vulkan");
    ncnn.families.push_back({.index = ncnn.compute.family,
                             .count = ncnn.compute.index + 1,
                             .flags = families[ncnn.compute.family].queueFlags});
  }
  ncnn.queue_context = &state;
  ncnn.lock_queue = [](void* data, std::uint32_t family, std::uint32_t index) {
    auto& lease = *static_cast<State*>(data);
    const auto& vk = *lease.screen->device().vulkan;
    if (vk.lock_queue) vk.lock_queue(vk.queue_context, family, index);
    lease.ncnn_submits.fetch_add(1, std::memory_order_relaxed);
  };
  ncnn.unlock_queue = [](void* data, std::uint32_t family, std::uint32_t index) {
    const auto& lease = *static_cast<const State*>(data);
    const auto& vk = *lease.screen->device().vulkan;
    if (vk.unlock_queue) vk.unlock_queue(vk.queue_context, family, index);
  };
  state.screen->set_source_color(options.color);
  state.screen->set_grade(options.grade);
  state.require_hdr = options.require_hdr;
  state.require_grade = options.grade.pq.has_value() || options.grade.sdr_anime.has_value();

  state.context = checked(vk::VkContext::adopt(detail::borrowed_compute(state.screen->device())));
  require(state.context->caps().enabled.storage_buffer_16bit, "le stockage FP16 de PlaceboScreen est absent");
  state.memory = checked(vk::MemoryAllocator::create(*state.context));
  state.pipelines = checked(vk::PipelineCache::create(*state.context));
  const auto shader = read_shader(ring_shader);
  constexpr std::array<std::uint32_t, 1> precision{1};
  state.store = checked(state.pipelines->get({.shader = "ring_store_f16",
                                              .constants = precision,
                                              .buffers = 1,
                                              .images = 1,
                                              .push_bytes = 8,
                                              .spirv = shader}));
  state.done.emplace(checked(vk::TimelineSemaphore::create(*state.context)));
  state.joined.emplace(checked(vk::TimelineSemaphore::create(*state.context)));
  const auto ring = checked(state.screen->create_ring(options.video_width, options.video_height,
                                                      options.slot_count, false, RingFormat::Rgba16Unorm));
  require(ring.size() == options.slot_count, "anneau Wayland incomplet");
  state.slots.reserve(ring.size());
  for (const auto& desc : ring) {
    require(desc.format == RingFormat::Rgba16Unorm && desc.image && desc.semaphore,
            "image du ring Wayland invalide");
    auto& slot = state.slots.emplace_back(State::Slot{.desc = desc});
    const VkImageViewCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = reinterpret_cast<VkImage>(desc.image),
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R16G16B16A16_UNORM,
        .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1}};
    require(state.context->fn().vkCreateImageView(state.context->device(), &info, nullptr, &slot.view) ==
                VK_SUCCESS,
            "vue de l'image du ring Wayland indisponible");
  }
}

ProductionScreenProbe::~ProductionScreenProbe() = default;

const GpuDevice& ProductionScreenProbe::render() const {
  return state_->screen->device();
}

const GpuDevice& ProductionScreenProbe::ncnn_render() const {
  return state_->ncnn_device;
}

std::uint64_t ProductionScreenProbe::ncnn_submissions() const {
  return state_->ncnn_submits.load(std::memory_order_relaxed);
}

const media::HwDeviceSource& ProductionScreenProbe::decode_device() const {
  const auto* devices = state_->screen->shared_devices();
  require(devices != nullptr, "PlaceboScreen n'a pas prêté d'appareil à FFmpeg");
  return *devices;
}

ProductionScreenProbe::ReadyPoint ProductionScreenProbe::join_decoded(ReadyPoint first, ReadyPoint second) {
  auto& state = *state_;
  require(first.semaphore != second.semaphore, "deux sémaphores de décodage distincts sont attendus");
  const std::array waits{native(first), native(second)};
  const std::array signals{state.joined->at(state.join_value + 1)};
  checked(state.context->enqueue_join(waits, signals, 0));
  checked(state.context->flush());
  return {reinterpret_cast<std::uintptr_t>(state.joined->handle()), ++state.join_value};
}

std::uintptr_t ProductionScreenProbe::completion() const {
  return reinterpret_cast<std::uintptr_t>(state_->done->handle());
}

void ProductionScreenProbe::wait(ReadyPoint point) const {
  checked(state_->context->wait_on_host(native(point)));
}

bool ProductionScreenProbe::pump_events() const {
  SDL_Event event{};
  while (SDL_PollEvent(&event)) {
    if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) return false;
  }
  return true;
}

ProductionScreenProbe::Receipt ProductionScreenProbe::present(RgbBufferView source, RingFrame frame,
                                                              const std::filesystem::path& snapshot,
                                                              std::int64_t target_us) {
  auto& state = *state_;
  auto& slot = state.slots[state.next];
  const auto& desc = slot.desc;
  const auto width = static_cast<std::uint32_t>(desc.width);
  const auto height = static_cast<std::uint32_t>(desc.height);
  require(source.buffer != 0 && source.bytes == std::size_t{width} * height * 6,
          "le ring attend trois plans RVB FP16 denses aux dimensions de la vidéo");
  if (!snapshot.empty()) require(!std::filesystem::exists(snapshot), "le fichier d'instantané existe déjà");
  const auto producer = native(source.ready);
  const auto semaphore = reinterpret_cast<VkSemaphore>(desc.semaphore);
  frame.slot = desc.index;
  frame.generation = desc.generation;
  frame.ready_value = slot.released + 1;
  if (frame.submitted_us == 0) frame.submitted_us = host_now_us();
  const vk::TimelinePoint ready{semaphore, frame.ready_value};
  const std::array waits{producer, vk::TimelinePoint{semaphore, slot.released}};
  const std::array signals{ready};
  const std::array buffers{vk::BufferView{
      .buffer = reinterpret_cast<VkBuffer>(source.buffer), .offset = source.offset, .size = source.bytes}};
  const std::array images{slot.view};
  const std::array dimensions{width, height};
  auto recorder = checked(vk::Recorder::begin(*state.context, *state.memory));
  checked(recorder.dispatch(*state.store, buffers, images, std::as_bytes(std::span(dimensions)),
                            {(width + 15) / 16, (height + 15) / 16, 1}));
  slot.read = checked(recorder.finish());
  checked(state.context->enqueue(
      *slot.read, slot.released == 0 ? std::span(waits).first(1) : std::span<const vk::TimelinePoint>(waits),
      signals, 0));
  checked(state.context->flush());

  if (!snapshot.empty()) {
    state.screen->snapshot_next(snapshot, 1, {.video_only = true, .presented = true});
  }
  const std::array osd{app::play::format_fps(state.stats.shown_fps) + " FPS"};
  auto shown = state.screen->show(
      app::play::ShowRequest{.frame = &frame, .osd = osd, .redraws_expected = true, .target_us = target_us});
  const auto freed = state.screen->retire(frame);
  state.screen->flush();
  require(freed.slot == desc.index && freed.generation == desc.generation &&
              freed.semaphore_value == frame.ready_value + 1,
          "PlaceboScreen a refusé la restitution du slot");
  slot.released = freed.semaphore_value;
  state.next = (state.next + 1) % state.slots.size();
  const auto timing = checked(std::move(shown));
  if (timing.presented) {
    require(timing.level == PresentLevel::Wayland, "le compositeur n'a pas fourni le retour wp_presentation");
    require(!state.require_hdr || state.screen->hdr_output(), "PlaceboScreen n'a pas présenté en HDR10 PQ");
    require(!state.require_grade || state.screen->has_grade(), "le grade demandé est indisponible");
    require(snapshot.empty() || std::filesystem::is_regular_file(snapshot),
            "le format de cible n'a pas fourni l'instantané exact demandé");
    if (state.first_submit == 0) state.first_submit = timing.present_us;
    state.stats.presented(timing.render_us, timing.present_us, !frame.repeated);
  }
  if (timing.feedback_id != 0 && timing.feedback_id != state.last_feedback && timing.visible_us > 0) {
    state.last_feedback = timing.feedback_id;
    if (state.first_visible == 0) state.first_visible = timing.visible_us;
    state.first_visible = std::min(state.first_visible, timing.visible_us);
    state.last_visible = std::max(state.last_visible, timing.visible_us);
    ++state.confirmations;
  }
  return {timing, {desc.semaphore, frame.ready_value}, freed};
}

ProductionScreenProbe::Cadence ProductionScreenProbe::cadence() const {
  const auto& state = *state_;
  const auto submitted = static_cast<std::uint64_t>(state.stats.presents);
  return {.submitted = submitted,
          .confirmed = state.confirmations,
          .submitted_fps = rate(state.first_submit, state.stats.last_present_us, submitted),
          .confirmed_fps = rate(state.first_visible, state.last_visible, state.confirmations)};
}

bool ProductionScreenProbe::hdr_output() const {
  return state_->screen->hdr_output();
}

std::string ProductionScreenProbe::output_description() const {
  return state_->screen->output_description();
}

render::GradeChoice default_anime_grade() {
  app::play::PlaySettings settings;
  settings.hdr_native = true;
  return app::play::grade_of(settings, 1000, std::nullopt, std::nullopt, false);
}

}  // namespace kirari::bake
