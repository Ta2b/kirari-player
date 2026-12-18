// The presentation feedback through wp_presentation (Wayland level): when Vulkan does not timestamp the
// frames, the compositor says when each one appeared. An event queue of our own, on SDL's connection; a
// feedback request (wp_presentation.feedback) just before each presentation, which the driver's commit in
// vkQueuePresentKHR carries along; a non-blocking readback on main. Requires the compositor's CLOCK_MONOTONIC
// clock, that of host_now_us (as mpv does). Nothing without Wayland, without wp_presentation or without
// wayland-client at build time (KIRARI_WITH_WAYLAND_PRESENTATION).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <spdlog/logger.h>

struct SDL_Window;

namespace kirari::app::play {

struct WaylandDone {
  std::uint64_t id = 0;
  std::int64_t visible_us = 0;   // 0: frame discarded by the compositor
  std::uint32_t refresh_ns = 0;  // refresh duration stated by the compositor; 0: unknown or VRR
  std::uint64_t msc = 0;         // the output's refresh counter (0: unknown)
  std::uint32_t flags = 0;       // wp_presentation_feedback.kind (vsync, hardware clock, zero copy…)
};

// The timestamp of a seen frame: what wp_presentation_feedback.presented says, in plain form.
struct ScreenStamp {
  std::uint64_t seq = 0;  // the presentation (PresentFeedback)
  std::int64_t presented_us = 0;
  std::uint32_t refresh_ns = 0;
  std::uint64_t msc = 0;
  std::uint32_t flags = 0;
  friend bool operator==(const ScreenStamp&, const ScreenStamp&) = default;
};
// The arguments of presented (64-bit seconds in two halves, nanoseconds, MSC in two halves).
ScreenStamp stamp_of(std::uint64_t seq, std::uint32_t sec_hi, std::uint32_t sec_lo, std::uint32_t nsec,
                     std::uint32_t refresh_ns, std::uint32_t seq_hi, std::uint32_t seq_lo,
                     std::uint32_t flags);
// <stats>.screen.tsv: the header, then one line per seen frame.
std::string_view screen_stamp_header();
std::string screen_stamp_line(const ScreenStamp& stamp);

class WaylandPresentation {
 public:
  // Nothing outside Wayland, without wp_presentation, or with a clock other than CLOCK_MONOTONIC.
  static std::unique_ptr<WaylandPresentation> open(SDL_Window* window,
                                                   const std::shared_ptr<spdlog::logger>& channel);
  virtual ~WaylandPresentation();
  WaylandPresentation(const WaylandPresentation&) = delete;
  WaylandPresentation& operator=(const WaylandPresentation&) = delete;

  // Just before presentation `id`: the feedback request, carried by the commit that follows.
  virtual void request(std::uint64_t id);
  // Without waiting: the feedback arrived since the last readback.
  virtual void read(std::vector<WaylandDone>& out);

  struct State;

 protected:
  // A simulated feedback source (PresentFeedback tests): no Wayland connection.
  WaylandPresentation();

 private:
  explicit WaylandPresentation(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

}  // namespace kirari::app::play
