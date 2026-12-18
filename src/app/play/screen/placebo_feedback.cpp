// The presentation feedback (interface in placebo_feedback.h): the functions of VK_EXT_present_timing and
// VK_KHR_present_wait2, loaded at run time; without their headers (KIRARI_PRESENT_FEEDBACK absent), only the
// Wayland level remains.
#include "app/play/screen/placebo_feedback.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <string_view>
#include <utility>
#include <vector>

#include <SDL3/SDL.h>

namespace kirari::app::play {

#if defined(VK_KHR_present_id2) && defined(VK_KHR_present_wait2) && defined(VK_EXT_present_timing)
#define KIRARI_PRESENT_FEEDBACK 1
#endif

namespace {
constexpr std::uint32_t kQueueSize = 16;     // times waiting to be read back in the driver
constexpr std::int64_t kMaxLeadUs = 25'000;  // lead of at most one target time
}  // namespace

// --- Loading and preparing each presentation ---

struct PresentFeedback::Api {
#ifdef KIRARI_PRESENT_FEEDBACK
  PFN_vkSetSwapchainPresentTimingQueueSizeEXT queue_size = nullptr;
  PFN_vkGetSwapchainTimingPropertiesEXT properties = nullptr;
  PFN_vkGetSwapchainTimeDomainPropertiesEXT domains = nullptr;
  PFN_vkGetPastPresentationTimingEXT past = nullptr;
  PFN_vkWaitForPresent2KHR wait = nullptr;
  PFN_vkGetCalibratedTimestampsKHR calibrated = nullptr;
#endif
};

struct PresentFeedback::TimingStorage {
#ifdef KIRARI_PRESENT_FEEDBACK
  VkPresentTimingInfoEXT info{.sType = VK_STRUCTURE_TYPE_PRESENT_TIMING_INFO_EXT};
  VkPresentTimingsInfoEXT infos{.sType = VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT};
  std::array<VkPastPresentationTimingEXT, kQueueSize> past{};
  std::array<VkPresentStageTimeEXT, kQueueSize> stages{};
#endif
};

PresentFeedback::PresentFeedback(pl_vulkan vk, PresentLevel level, const PresentCaps& caps,
                                 std::shared_ptr<spdlog::logger> channel,
                                 std::unique_ptr<WaylandPresentation> wayland)
    : vk_(vk),
      level_(level),
      caps_(caps),
      channel_(std::move(channel)),
      api_(std::make_unique<Api>()),
      wayland_(std::move(wayland)),
      timing_(std::make_unique<TimingStorage>()) {
#ifdef KIRARI_PRESENT_FEEDBACK
  // Without a device (tests), no function: present timing falls back at once.
  const auto load = [&](auto& into, const char* fn) {
    if (vk_ == nullptr) return;
    into = reinterpret_cast<std::remove_reference_t<decltype(into)>>(vk_->get_proc_addr(vk_->instance, fn));
  };
  load(api_->queue_size, "vkSetSwapchainPresentTimingQueueSizeEXT");
  load(api_->properties, "vkGetSwapchainTimingPropertiesEXT");
  load(api_->domains, "vkGetSwapchainTimeDomainPropertiesEXT");
  load(api_->past, "vkGetPastPresentationTimingEXT");
  load(api_->wait, "vkWaitForPresent2KHR");
  if (caps_.calibrated) load(api_->calibrated, "vkGetCalibratedTimestampsKHR");
  const bool timing = level_ == PresentLevel::Timing || level_ == PresentLevel::TimingAbsolute;
  if (timing && (api_->queue_size == nullptr || api_->past == nullptr || api_->domains == nullptr))
    fall_back("fonctions de present timing absentes");
  // The first visible pixel if the surface timestamps it, otherwise the first pixel out.
  stage_ = (caps_.present_stages & VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT) != 0
               ? VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT
               : VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT;
  if (timing_level(level_) && (caps_.present_stages & stage_) == 0)
    fall_back("la surface ne date ni le premier pixel visible ni sorti");
#endif
}

PresentFeedback::~PresentFeedback() {
  channel_->info(
      "présentation : niveau {}, {} présentées, {} revenues ({} écartées), {} perdues, {} sans demande de "
      "date, {} file pleine ; {:.3f} Hz mesurés, latence de sortie {} µs",
      name(level_), ledger_.issued(), ledger_.returned(), discarded_, ledger_.lost(), ledger_.untimed(),
      queue_full_, clock_.hz(), clock_.output_latency_us());
}

const pl_vulkan_present* PresentFeedback::prepare(pl_swapchain swapchain, std::int64_t now_us,
                                                  std::int64_t target_us) {
  read_ = FeedbackRead{};
  std::uint64_t recreations = 0;
  const VkSwapchainKHR sw = pl_vulkan_swapchain_current(swapchain, &recreations);
  if (sw == VK_NULL_HANDLE) return nullptr;
  if (recreations != recreations_) {
    recreations_ = recreations;
    new_swapchain(sw, now_us);
  }
  drop_if_silent();
  if (level_ == PresentLevel::Wayland) {
    prepare_wayland(now_us);
    return nullptr;
  }
  const bool timing = level_ == PresentLevel::Timing || level_ == PresentLevel::TimingAbsolute;
  if (timing) {
    if (domain_.due(now_us)) calibrate(sw, now_us);
    read_back(sw, now_us);
  } else if (level_ == PresentLevel::Wait) {
    poll_wait(sw, now_us);
  }
  // A target time only at the TimingAbsolute level in VRR: the measured output latency removed, never in the
  // past nor more than kMaxLeadUs ahead.
  if (level_ != PresentLevel::TimingAbsolute || fixed_refresh() || target_us == 0) {
    target_us = 0;
  } else {
    target_us -= clock_.output_latency_us();
    target_us = target_us <= now_us ? 0 : std::min(target_us, now_us + kMaxLeadUs);
  }
  const core::PresentLedger::Issue issue = ledger_.issue(now_us, target_us, wants_timing(timing));
  last_id_ = issue.id;
  // Wait and Timing only: the swapchain has VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR (present_flags).
  present_ = pl_vulkan_present{.present_id = caps_.present_id2 ? issue.id : 0, .timing = nullptr};
#ifdef KIRARI_PRESENT_FEEDBACK
  if (timing && issue.timing) {
    VkPresentTimingInfoEXT& info = timing_->info;
    info = VkPresentTimingInfoEXT{.sType = VK_STRUCTURE_TYPE_PRESENT_TIMING_INFO_EXT};
    info.timeDomainId = domain_id_;
    info.presentStageQueries = stage_;
    info.targetTimeDomainPresentStage = stage_;
    info.targetTime = target_us != 0 ? target_time(target_us) : 0;
    if (info.targetTime != 0) {
      // At a fixed refresh rate, at the refresh closest to the target time.
      if (refresh_duration_ != 0 && refresh_interval_ == refresh_duration_)
        info.flags |= VK_PRESENT_TIMING_INFO_PRESENT_AT_NEAREST_REFRESH_CYCLE_BIT_EXT;
    }
    timing_->infos = VkPresentTimingsInfoEXT{
        .sType = VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT, .swapchainCount = 1, .pTimingInfos = &info};
    present_.timing = &timing_->infos;
  }
#endif
  return present_.present_id != 0 ? &present_ : nullptr;
}

// Present timing that cannot timestamp: wp_presentation if it is open (it timestamps), otherwise polling.
void PresentFeedback::fall_back(std::string_view why) {
  level_ = fallback_level(wayland_ != nullptr, caps_);
  ledger_.forget();
  channel_->warn("présentation : {}, niveau {}", why, name(level_));
}

// Present timing that returns nothing (NVIDIA 615 under KDE Wayland: 0 frames returned) falls back.
void PresentFeedback::drop_if_silent() {
  if (timing_level(level_) && feedback_silent(ledger_.issued(), ledger_.returned()))
    fall_back(std::format("aucun retour après {} présentations", ledger_.issued()));
}

// At the Timing level, the time is only requested with a calibrated time domain, and never beyond the slots
// of the driver's feedback queue: a presentation into a full queue fails
// (VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT). The specification considers it queued, but this error path is the
// least reliable in drivers (NVIDIA 615 under Linux: its fence is never signalled, see the libplacebo fix);
// so it is not taken. Only timed presentations are in flight in the ledger.
bool PresentFeedback::wants_timing(bool timing) const {
  if (!timing) return true;
  return domain_.known() && level_ != PresentLevel::Wait && ledger_.in_flight() < kQueueSize;
}

void PresentFeedback::submitted(VkResult result) {
#ifdef KIRARI_PRESENT_FEEDBACK
  if (result == VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT) {
    ++queue_full_;
    ledger_.queue_full();
  }
#else
  (void)result;
#endif
}

// --- Swapchain, properties and time domain ---

void PresentFeedback::new_swapchain(VkSwapchainKHR swapchain, std::int64_t now_us) {
  clock_.reset();  // from one mode to another (60 then 144 Hz), the previous times would distort the grid
  if (level_ == PresentLevel::Wayland) return;  // the compositor's feedback follows the surface
  ledger_.forget();
  domain_.reset();
  local_domain_ = false;
  properties_counter_ = UINT64_MAX;
  domains_counter_ = UINT64_MAX;
  (void)now_us;  // calibrating the local domain happens at the first presentation (prepare)
#ifdef KIRARI_PRESENT_FEEDBACK
  if (level_ != PresentLevel::Timing && level_ != PresentLevel::TimingAbsolute) return;
  if (const VkResult r = api_->queue_size(vk_->device, swapchain, kQueueSize); r != VK_SUCCESS) {
    fall_back(std::format("vkSetSwapchainPresentTimingQueueSizeEXT a échoué ({})", static_cast<int>(r)));
    return;
  }
  read_properties(swapchain);
  choose_domain(swapchain);
  if (!domain_.known() && !local_domain_) fall_back("aucun domaine de temps lisible");
#else
  (void)swapchain;
#endif
}

void PresentFeedback::read_properties(VkSwapchainKHR swapchain) {
#ifdef KIRARI_PRESENT_FEEDBACK
  if (api_->properties == nullptr) return;
  VkSwapchainTimingPropertiesEXT props{.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_TIMING_PROPERTIES_EXT};
  std::uint64_t counter = 0;
  const VkResult r = api_->properties(vk_->device, swapchain, &props, &counter);
  if (r != VK_SUCCESS) return;  // VK_NOT_READY: not known yet, read again at the next counter
  properties_counter_ = counter;
  if (props.refreshDuration != refresh_duration_ || props.refreshInterval != refresh_interval_) {
    channel_->info("présentation : rafraîchissement {} ns, intervalle {}", props.refreshDuration,
                   props.refreshInterval == UINT64_MAX ? std::string("variable")
                                                       : std::to_string(props.refreshInterval) + " ns");
  }
  const RefreshState before = refresh_state();
  refresh_duration_ = props.refreshDuration;
  refresh_interval_ = props.refreshInterval;
  if (refresh_state() != before) refresh_changed_ = true;
#else
  (void)swapchain;
#endif
}

#ifdef KIRARI_PRESENT_FEEDBACK
namespace {

// host_now_us's clock as Vulkan sees it: under Windows, CLOCK_MONOTONIC does not exist; requesting it would
// make the calibration fail, and the Timing level would never timestamp anything.
struct HostDomain {
  VkTimeDomainKHR kind;
  std::uint64_t ticks_per_second;
};
HostDomain host_domain() {
#if defined(_WIN32)
  return {VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR, SDL_GetPerformanceFrequency()};
#else
  return {VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR, 1'000'000'000ULL};
#endif
}

}  // namespace
#endif

void PresentFeedback::choose_domain(VkSwapchainKHR swapchain) {
#ifdef KIRARI_PRESENT_FEEDBACK
  VkSwapchainTimeDomainPropertiesEXT props{.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_TIME_DOMAIN_PROPERTIES_EXT};
  std::uint64_t counter = 0;
  if (api_->domains(vk_->device, swapchain, &props, &counter) != VK_SUCCESS || props.timeDomainCount == 0)
    return;
  std::vector<VkTimeDomainKHR> kinds(props.timeDomainCount);
  std::vector<std::uint64_t> ids(props.timeDomainCount);
  props.pTimeDomains = kinds.data();
  props.pTimeDomainIds = ids.data();
  const VkResult r = api_->domains(vk_->device, swapchain, &props, &counter);
  if (r != VK_SUCCESS && r != VK_INCOMPLETE) return;
  domains_counter_ = counter;
  domain_.reset();
  local_domain_ = false;
  host_ticks_.reset();
  // host_now_us's clock as is (CLOCK_MONOTONIC under Linux, the performance counter under Windows); otherwise
  // a local domain recalibrated on the host.
  const VkTimeDomainKHR host = host_domain().kind;
  int local = -1;
  for (std::uint32_t i = 0; i < props.timeDomainCount; ++i) {
    if (kinds[i] == host) {
      domain_kind_ = kinds[i];
      domain_id_ = ids[i];
      domain_.set_monotonic();
      return;
    }
    if (local < 0 && (kinds[i] == VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT ||
                      kinds[i] == VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT))
      local = static_cast<int>(i);
  }
  if (local < 0 || api_->calibrated == nullptr) return;
  domain_kind_ = kinds[static_cast<std::size_t>(local)];
  domain_id_ = ids[static_cast<std::size_t>(local)];
  local_domain_ = true;  // unknown until the first calibration (prepare)
#else
  (void)swapchain;
#endif
}

void PresentFeedback::calibrate(VkSwapchainKHR swapchain, std::int64_t now_us) {
#ifdef KIRARI_PRESENT_FEEDBACK
  if (!local_domain_ || api_->calibrated == nullptr) return;
  const HostDomain host = host_domain();
  const VkSwapchainCalibratedTimestampInfoEXT local{
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CALIBRATED_TIMESTAMP_INFO_EXT,
      .swapchain = swapchain,
      .presentStage = domain_kind_ == VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT ? stage_ : 0,
      .timeDomainId = domain_id_};
  const std::array<VkCalibratedTimestampInfoKHR, 2> infos{{
      {.sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR,
       .pNext = &local,
       .timeDomain = static_cast<VkTimeDomainKHR>(domain_kind_)},
      {.sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, .timeDomain = host.kind},
  }};
  std::array<std::uint64_t, 2> stamps{};
  std::uint64_t deviation = 0;
  if (api_->calibrated(vk_->device, 2, infos.data(), stamps.data(), &deviation) == VK_SUCCESS)
    domain_.calibrate(stamps[0], host_ticks_to_ns(stamps[1], host.ticks_per_second), now_us);
#else
  (void)swapchain;
  (void)now_us;
#endif
}

#ifdef KIRARI_PRESENT_FEEDBACK
// A time read back in host time (µs). The host domain has no offset: CLOCK_MONOTONIC is in ns; Windows's
// counter in ns or in ticks, depending on the driver (host_stamp_in_ticks, learned once).
std::int64_t PresentFeedback::host_us_of(VkTimeDomainKHR domain, std::uint64_t time, std::int64_t now_us) {
  const HostDomain host = host_domain();
  if (domain != host.kind) return domain_.to_host_us(time);
  if (host.kind == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR) return static_cast<std::int64_t>(time / 1000);
  if (!host_ticks_) {
    host_ticks_ = host_stamp_in_ticks(time, host.ticks_per_second, now_us);
    channel_->info("présentation : dates du compteur de performance en {}", *host_ticks_ ? "tics" : "ns");
  }
  if (*host_ticks_) return static_cast<std::int64_t>(host_ticks_to_ns(time, host.ticks_per_second) / 1000);
  return static_cast<std::int64_t>(time / 1000);
}

// A host time (µs) as a target time of the chosen domain; 0 as long as the counter's unit is not known.
std::uint64_t PresentFeedback::target_time(std::int64_t target_us) const {
  const HostDomain host = host_domain();
  if (domain_kind_ != host.kind || host.kind == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR)
    return domain_.to_domain_ns(target_us);
  if (!host_ticks_) return 0;
  const std::uint64_t ns = domain_.to_domain_ns(target_us);
  return *host_ticks_ ? host_ns_to_ticks(ns, host.ticks_per_second) : ns;
}
#endif

// --- Reading back at the Timing and Wait levels ---

void PresentFeedback::read_back(VkSwapchainKHR swapchain, std::int64_t now_us) {
#ifdef KIRARI_PRESENT_FEEDBACK
  if (ledger_.in_flight() == 0) return;
  TimingStorage& t = *timing_;
  for (std::size_t i = 0; i < kQueueSize; ++i) {
    t.stages[i] = VkPresentStageTimeEXT{};
    t.past[i] = VkPastPresentationTimingEXT{.sType = VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_EXT,
                                            .presentStageCount = 1,
                                            .pPresentStages = &t.stages[i]};
  }
  const VkPastPresentationTimingInfoEXT info{
      .sType = VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_INFO_EXT,
      .flags = VK_PAST_PRESENTATION_TIMING_ALLOW_PARTIAL_RESULTS_BIT_EXT |
               VK_PAST_PRESENTATION_TIMING_ALLOW_OUT_OF_ORDER_RESULTS_BIT_EXT,
      .swapchain = swapchain};
  VkPastPresentationTimingPropertiesEXT props{
      .sType = VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_PROPERTIES_EXT,
      .presentationTimingCount = kQueueSize,
      .pPresentationTimings = t.past.data()};
  const VkResult r = api_->past(vk_->device, &info, &props);
  if (r != VK_SUCCESS && r != VK_INCOMPLETE) return;
  if (props.timingPropertiesCounter != properties_counter_) read_properties(swapchain);
  if (props.timeDomainsCounter != domains_counter_) choose_domain(swapchain);
  for (std::uint32_t i = 0; i < props.presentationTimingCount && i < kQueueSize; ++i) {
    const VkPastPresentationTimingEXT& p = t.past[i];
    if (p.presentStageCount == 0 || p.pPresentStages[0].time == 0) continue;  // not timestamped yet
    const std::uint64_t ns = p.pPresentStages[0].time;
    accept(p.presentId, host_us_of(p.timeDomain, ns, now_us), true);
  }
#else
  (void)swapchain;
  (void)now_us;
#endif
}

void PresentFeedback::poll_wait(VkSwapchainKHR swapchain, std::int64_t now_us) {
#ifdef KIRARI_PRESENT_FEEDBACK
  if (api_->wait == nullptr || !caps_.present_wait2) return;
  // Polled only (delay 0): the blocking wait spins idle in some drivers. The time is only that of the poll:
  // it confirms the display without feeding the vblank grid.
  for (int i = 0; i < 4; ++i) {
    const std::uint64_t id = ledger_.oldest();
    if (id == 0) return;
    const VkPresentWait2InfoKHR info{
        .sType = VK_STRUCTURE_TYPE_PRESENT_WAIT_2_INFO_KHR, .presentId = id, .timeout = 0};
    if (api_->wait(vk_->device, swapchain, &info) != VK_SUCCESS) return;
    accept(id, now_us, false);
  }
#else
  (void)swapchain;
  (void)now_us;
#endif
}

// --- Niveau Wayland ---

void PresentFeedback::record_stamps(const std::filesystem::path& file) {
  if (!wayland_ || file.empty()) return;
  stamps_.open(file, std::ios::binary | std::ios::trunc);
  if (stamps_) stamps_ << screen_stamp_header();
}

// wp_presentation: no Vulkan identifier (the swapchain has none), the request goes to the compositor.
void PresentFeedback::prepare_wayland(std::int64_t now_us) {
  read_wayland();
  const core::PresentLedger::Issue issue = ledger_.issue(now_us, 0, wayland_ != nullptr);
  last_id_ = issue.id;
  if (wayland_ && issue.timing) wayland_->request(issue.id);
}

void PresentFeedback::read_wayland() {
  if (!wayland_) return;
  wayland_done_.clear();
  wayland_->read(wayland_done_);
  for (const WaylandDone& done : wayland_done_) {
    if (stamps_.is_open())
      stamps_ << screen_stamp_line(ScreenStamp{.seq = done.id,
                                               .presented_us = done.visible_us,
                                               .refresh_ns = done.refresh_ns,
                                               .msc = done.msc,
                                               .flags = done.flags});
    if (done.visible_us == 0) {
      if (ledger_.report(done.id, 0)) ++discarded_;
      continue;
    }
    // Each feedback states the output's state, 0 included: otherwise a non-zero period would stay after
    // switching to VRR (KWin full screen), and the vblank grid of a stale fixed refresh rate would still
    // choose the frames.
    refresh_duration_ = done.refresh_ns;
    if (const RefreshState state = wayland_refresh_state(done.refresh_ns, done.flags);
        state != wayland_state_) {
      wayland_state_ = state;
      refresh_changed_ = true;
      clock_.reset();
    }
    accept(done.id, done.visible_us, true);
  }
}

// --- Feedback matched to its presentation ---

void PresentFeedback::accept(std::uint64_t id, std::int64_t visible_us, bool dated) {
  const auto sample = ledger_.report(id, visible_us);
  if (!sample) return;
  if (dated) {
    // The announced period (swapchain or compositor) numbers the vblanks: without it, presentations at each
    // new frame would make it learn the content's frame rate.
    clock_.set_nominal_period(static_cast<double>(refresh_duration_) / 1000.0);
    clock_.observe(sample->visible_us, sample->id, sample->target_us);
  }
  read_ = FeedbackRead{.id = sample->id, .target_us = sample->target_us, .visible_us = sample->visible_us};
  if (const auto grid = clock_.grid(); grid && dated)
    read_.vsync_k = std::llround(grid->index_of(static_cast<double>(sample->visible_us)));
}

}  // namespace kirari::app::play
