// The presentation feedback level: what the device, the surface and the compositor allow us to know about the
// display instant of each frame, from the poorest to the richest. Pure: placebo_open.cpp reads the
// capabilities, this file chooses.
//   Open:            no feedback, presentation by sampling (VsyncPhase).
//   Wayland:         wp_presentation, the compositor's instant.
//   Wait:            VK_KHR_present_id2 + present_wait2, the end of presentation of each frame.
//   Timing:          VK_EXT_present_timing, the instant of the first pixel, read back afterwards.
//   TimingAbsolute:  present timing with a target date (presentAtAbsoluteTime).
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace kirari::app::play {

// --- Levels, requests and capabilities ---

enum class PresentLevel : std::uint8_t { Open, Wayland, Wait, Timing, TimingAbsolute };

// --present=…: auto chooses the best available level; a named level is never exceeded, and falls back to the
// best one below, except wait (the default, options.h), which takes a level that timestamps when there is one
// (choose_present_level). timing reads the dates back without targeting any; timing-absolute targets a date
// (presentAtAbsoluteTime), to compare the two. open does without any feedback. Diagnostic trials (the RTX
// 4070 Laptop freeze, present_watch.h), each one adds a piece to open: bare only enables the extensions and
// features, poll the Wait level (present_id2 and present_wait2, without present timing), timing-plain the
// Timing level with libplacebo's swapchain.
enum class PresentWanted : std::uint8_t {
  Open,
  Auto,
  Wayland,
  Wait,
  Timing,
  TimingAbsolute,
  Bare,
  Poll,
  TimingPlain
};

// What the device (enabled features) and the surface (capabilities) offer.
struct PresentCaps {
  bool present_id2 = false;           // feature and surface capability
  bool present_wait2 = false;         // idem
  bool timing = false;                // VkPhysicalDevicePresentTimingFeaturesEXT::presentTiming and the
                                      // surface
  bool timing_absolute = false;       // presentAtAbsoluteTime, of the device and of the surface
  std::uint32_t present_stages = 0;   // VkPresentStageFlagsEXT the surface can timestamp
  bool calibrated = false;            // VK_KHR_calibrated_timestamps (GPU clock aligned on the host)
  bool wayland_presentation = false;  // wp_presentation offered by the compositor
};

constexpr std::optional<PresentWanted> parse_present_trial(std::string_view text) {
  if (text == "bare") return PresentWanted::Bare;
  if (text == "poll") return PresentWanted::Poll;
  if (text == "timing-plain") return PresentWanted::TimingPlain;
  return std::nullopt;
}

constexpr std::optional<PresentWanted> parse_present(std::string_view text) {
  if (text == "open") return PresentWanted::Open;
  if (text == "auto") return PresentWanted::Auto;
  if (text == "wayland") return PresentWanted::Wayland;
  if (text == "wait") return PresentWanted::Wait;
  if (text == "timing") return PresentWanted::Timing;
  if (text == "timing-absolute") return PresentWanted::TimingAbsolute;
  return parse_present_trial(text);
}

constexpr std::string_view name(PresentLevel level) {
  switch (level) {
    case PresentLevel::Open:
      return "open";
    case PresentLevel::Wayland:
      return "wayland";
    case PresentLevel::Wait:
      return "wait";
    case PresentLevel::Timing:
      return "timing";
    case PresentLevel::TimingAbsolute:
      return "timing-absolute";
  }
  return "open";
}

// --- Choosing the level ---

constexpr bool available(PresentLevel level, const PresentCaps& caps) {
  switch (level) {
    case PresentLevel::Open:
      return true;
    case PresentLevel::Wayland:
      return caps.wayland_presentation;
    case PresentLevel::Wait:
      return caps.present_id2 && caps.present_wait2;
    case PresentLevel::Timing:
      // present timing timestamps frames by their identifier: present_id2 is required.
      return caps.timing && caps.present_id2;
    case PresentLevel::TimingAbsolute:
      return caps.timing && caps.timing_absolute && caps.present_id2;
  }
  return false;
}

// wp_presentation opens for any request other than open: it is the timestamped level that wait (the default),
// auto and timing fall back to when present timing is missing or returns nothing.
constexpr bool wants_wayland(PresentWanted wanted) {
  return wanted != PresentWanted::Open;
}

// The level kept: never above what is requested nor what is offered. Open stays Open. A level that timestamps
// the display comes before the one that only samples (without a date, no vblank grid). At --present=wait, the
// default: wp_presentation first (CachyOS), otherwise present timing read back afterwards (Timing, never a
// target date), otherwise sampling. Without this, Windows and X11 would never have a vblank grid, which
// CachyOS has. Silent present timing falls back to sampling (feedback_silent).
constexpr PresentLevel choose_present_level(const PresentCaps& caps, PresentWanted wanted) {
  using enum PresentLevel;
  if (wanted == PresentWanted::Open) return Open;
  if (wanted == PresentWanted::Wayland) return available(Wayland, caps) ? Wayland : Open;
  if (wanted != PresentWanted::Wait) {
    // The target date only at auto and timing-absolute: timing only reads back.
    if (wanted != PresentWanted::Timing && available(TimingAbsolute, caps)) return TimingAbsolute;
    if (available(Timing, caps)) return Timing;
  }
  if (available(Wayland, caps)) return Wayland;
  if (wanted == PresentWanted::Wait && available(Timing, caps)) return Timing;
  return available(Wait, caps) ? Wait : Open;
}

// choose_present_level, with the diagnostic trials.
constexpr PresentLevel choose_trial_level(const PresentCaps& caps, PresentWanted wanted) {
  switch (wanted) {
    case PresentWanted::Bare:
      return PresentLevel::Open;
    case PresentWanted::Poll:
      return available(PresentLevel::Wait, caps) ? PresentLevel::Wait : PresentLevel::Open;
    case PresentWanted::TimingPlain:
      return choose_present_level(caps, PresentWanted::Timing);
    default:
      return choose_present_level(caps, wanted);
  }
}

constexpr bool timing_level(PresentLevel level) {
  return level == PresentLevel::Timing || level == PresentLevel::TimingAbsolute;
}

// What present timing says of a presentation read back: without a date yet, it is asked again; complete
// without a date, it was dropped before the display and will not be returned any more. Its place in the
// driver's queue is free again: kept in flight, a few of them would stop the date requests for good.
enum class TimingReport : std::uint8_t { Waiting, Dropped, Dated };
constexpr TimingReport timing_report(bool complete, std::uint32_t stages, std::uint64_t time) {
  if (stages > 0 && time != 0) return TimingReport::Dated;
  return complete ? TimingReport::Dropped : TimingReport::Waiting;
}

// Present timing stays silent: kSilentPresents presentations sent, no date returned. The level then falls
// back to fallback_level: wp_presentation if it is open, otherwise sampling if it is offered, otherwise
// nothing (a "wait" level without present_wait2 would sample nothing and mislead the log).
inline constexpr std::uint64_t kSilentPresents = 120;
constexpr bool feedback_silent(std::uint64_t issued, std::uint64_t dated) {
  return dated == 0 && issued >= kSilentPresents;
}
constexpr PresentLevel fallback_level(bool wayland_open, const PresentCaps& caps) {
  if (wayland_open) return PresentLevel::Wayland;
  return available(PresentLevel::Wait, caps) ? PresentLevel::Wait : PresentLevel::Open;
}

// --- Swapchain ---

// Swapchain outside Open and Wayland: 4 images, 2 in flight (one image targeted ahead, one on the screen);
// Open and Wayland keep the default one (kSwapchainDepth, libplacebo chooses the number of images).
struct SwapchainShape {
  int min_images = 0;  // 0: libplacebo chooses
  int depth = 0;       // 0: kSwapchainDepth
};
constexpr SwapchainShape swapchain_shape(PresentLevel level) {
  if (level == PresentLevel::Open || level == PresentLevel::Wayland) return {};
  return {.min_images = 4, .depth = 2};
}
// The timing-plain trial keeps libplacebo's swapchain.
constexpr SwapchainShape swapchain_shape(PresentLevel level, PresentWanted wanted) {
  return wanted == PresentWanted::TimingPlain ? SwapchainShape{} : swapchain_shape(level);
}

// A "suboptimal" swapchain (VK_SUBOPTIMAL_KHR) is no longer rebuilt by libplacebo at the next frame
// (allow_suboptimal, placebo_open.cpp): a size change already rebuilds it (acquire), and a driver that
// answers "suboptimal" during a whole resize or a switch to full screen would have it rebuilt at every frame.
// It is rebuilt when the state lasts kSuboptimalSettleUs at an equal size (screen change, format change).
// since_us: the first round where it was seen, 0: not suboptimal. Pure.
inline constexpr std::int64_t kSuboptimalSettleUs = 250'000;
constexpr bool suboptimal_settled(std::int64_t since_us, std::int64_t now_us) {
  return since_us != 0 && now_us - since_us >= kSuboptimalSettleUs;
}

// --- Screen refresh rate ---

// The refresh rate state read by present timing: VkSwapchainTimingPropertiesEXT signals VRR by an interval of
// UINT64_MAX, a fixed rate by an interval equal to the duration of one refresh; nothing as long as the
// duration is not known.
enum class RefreshState { Unknown, Fixed, Variable };
constexpr RefreshState vrr_state(std::uint64_t duration_ns, std::uint64_t interval_ns) {
  if (duration_ns == 0) return RefreshState::Unknown;
  if (interval_ns == UINT64_MAX) return RefreshState::Variable;
  if (interval_ns == duration_ns) return RefreshState::Fixed;
  return RefreshState::Unknown;
}

// The refresh rate state read by wp_presentation: the refresh duration of each feedback, 0 when the output no
// longer has a constant rate (VRR) or when it is unknown, and the WP_PRESENTATION_FEEDBACK_KIND_VSYNC flag,
// without which the frame did not go out at the vblank (tearing). Fixed only with both; the protocol does not
// tell VRR apart from an unknown refresh.
inline constexpr std::uint32_t kWaylandKindVsync = 0x1;
constexpr RefreshState wayland_refresh_state(std::uint32_t refresh_ns, std::uint32_t flags) {
  return refresh_ns != 0 && (flags & kWaylandKindVsync) != 0 ? RefreshState::Fixed : RefreshState::Unknown;
}

// --- Host clock ---

// A host clock reading returned by Vulkan, in nanoseconds. Under Linux the CLOCK_MONOTONIC domain is already
// in ns (per_second = 1e9). Under Windows this domain does not exist: host_now_us's clock there is the
// performance counter (VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER), returned in ticks. Without overflow: the
// integer part and the remainder are converted separately.
constexpr std::uint64_t host_ticks_to_ns(std::uint64_t ticks, std::uint64_t per_second) {
  if (per_second == 0 || per_second == 1'000'000'000ULL) return ticks;
  return (ticks / per_second) * 1'000'000'000ULL + (ticks % per_second) * 1'000'000'000ULL / per_second;
}

// The reverse: host ns into counter ticks, without overflow.
constexpr std::uint64_t host_ns_to_ticks(std::uint64_t ns, std::uint64_t per_second) {
  if (per_second == 0 || per_second == 1'000'000'000ULL) return ns;
  return (ns / 1'000'000'000ULL) * per_second + (ns % 1'000'000'000ULL) * per_second / 1'000'000'000ULL;
}

// A present timing date in Windows's performance counter domain: the specification gives dates in ns, a
// driver can return them in counter ticks. A presentation comes back less than a second after it was sent:
// the reading closest to the host time now_us is the right one. True for ticks. At 10 MHz, the two readings
// differ by a factor of 100: no confusion is possible after startup.
constexpr bool host_stamp_in_ticks(std::uint64_t value, std::uint64_t per_second, std::int64_t now_us) {
  if (per_second == 0 || per_second == 1'000'000'000ULL) return false;
  const auto as_ns = static_cast<std::int64_t>(value / 1000);
  const auto as_ticks = static_cast<std::int64_t>(host_ticks_to_ns(value, per_second) / 1000);
  const auto distance = [now_us](std::int64_t us) { return us > now_us ? us - now_us : now_us - us; };
  return distance(as_ticks) < distance(as_ns);
}

// --- Lost surface, snapshot ---

// The images that fail in a row on a visible window, with a healthy device, at their acquisition or at their
// presentation (a driver says a lost surface first to either): lost surface (VK_ERROR_SURFACE_LOST_KHR,
// unplugged screen that the compositor destroyed). Nothing brings it back in this process: beyond
// kLostSurfaceUs, the screen says so and playback restarts (as for a lost GPU), instead of an endlessly
// frozen image under the continuing sound.
inline constexpr std::int64_t kLostSurfaceUs = 3'000'000;
class AcquireStreak {
 public:
  // A failure at now_us; true when the failures have lasted kLostSurfaceUs without an image presented.
  constexpr bool failed(std::int64_t now_us) {
    if (since_us_ == 0) since_us_ = now_us;
    return now_us - since_us_ >= kLostSurfaceUs;
  }
  // An image presented, or a hidden window (nothing is requested there): the series stops.
  constexpr void reset() { since_us_ = 0; }

 private:
  std::int64_t since_us_ = 0;
};

// The snapshot keeps the window's colour space: always for ".pq.ppm" on a PQ output, and for any SDR window.
// An HDR window captured as SDR goes through sRGB.
constexpr bool snapshot_keeps_target(bool pq_file, bool target_hdr) {
  return pq_file || !target_hdr;
}

}  // namespace kirari::app::play
