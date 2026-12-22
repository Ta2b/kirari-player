// The presentation feedback at the Timing and Wait levels: an identifier on each presentation, the time
// requested from the driver (VK_EXT_present_timing) and read back without waiting on the next round, or, at
// the Wait level, the end of each presentation polled (vkWaitForPresent2KHR, delay 0). The times read back
// feed core::VblankClock; the ledger (core/present_ledger.h) matches each feedback with its presentation.
// Everything happens on main, between pl_swapchain_start_frame and the submission, the only moment
// libplacebo's VkSwapchainKHR is safe. Nothing is created at the Open level, the ordinary presentation. The
// Wayland level goes through wp_presentation (placebo_wayland.h).
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <libplacebo/swapchain.h>
#include <libplacebo/vulkan.h>
#include <spdlog/logger.h>

#include "app/play/screen/placebo_wayland.h"
#include "app/play/session/present_level.h"
#include "core/present_ledger.h"
#include "core/vblank_clock.h"

namespace kirari::app::play {

// The last feedback read, for --stats.
struct FeedbackRead {
  std::uint64_t id = 0;  // 0: nothing read this round
  std::int64_t target_us = 0;
  std::int64_t visible_us = 0;
  std::int64_t vsync_k = -1;  // vblank number on VblankClock's grid; −1 without a grid
};

#ifdef VK_EXT_present_timing
// What one presentation asks of present timing: the time of `stage` in the domain, and a target time in it
// (0: none, as soon as possible).
VkPresentTimingInfoEXT timing_request(std::uint64_t domain_id, std::uint32_t stage, std::uint64_t target);
// libplacebo's patch puts this structure in the VkPresentTimingsInfoEXT of the presentation itself. Its field
// is a void*: given the outer structure instead, a driver would read a relative target time hours away.
inline void request_timing(pl_vulkan_present& present, const VkPresentTimingInfoEXT& info) {
  present.timing = &info;
}
#endif

class PresentFeedback {
 public:
  // wayland: the source of feedback at the Wayland level (placebo_wayland.h); at the Timing levels, the
  // fallback.
  PresentFeedback(pl_vulkan vk, PresentLevel level, const PresentCaps& caps,
                  std::shared_ptr<spdlog::logger> channel, std::unique_ptr<WaylandPresentation> wayland = {});
  ~PresentFeedback();
  PresentFeedback(const PresentFeedback&) = delete;
  PresentFeedback& operator=(const PresentFeedback&) = delete;

  // Between start_frame and the submission: reads back what has returned, then prepares the outgoing
  // presentation (target_us: target time in host time, 0 for none). The pointer holds until submitted().
  const pl_vulkan_present* prepare(pl_swapchain swapchain, std::int64_t now_us, std::int64_t target_us);
  // The result of vkQueuePresentKHR (pl_vulkan_swapchain_submit).
  void submitted(VkResult result);
  // The Wayland level, without a swapchain (prepare calls it): reads back the compositor's feedback, then
  // requests that of the outgoing presentation. Open to tests, with a simulated feedback source.
  void prepare_wayland(std::int64_t now_us);

  // The effective level: Timing falls back (Wayland if it is open, otherwise Wait) without a readable time
  // domain or when nothing returns (present_level.h: feedback_silent).
  PresentLevel level() const { return level_; }
  std::uint64_t last_id() const { return last_id_; }
  const FeedbackRead& last_read() const { return read_; }
  const core::VblankClock& clock() const { return clock_; }
  // The swapchain's timing properties: refresh duration and interval (UINT64_MAX in VRR), in ns; 0 as long as
  // unknown.
  std::uint64_t refresh_duration_ns() const { return refresh_duration_; }
  std::uint64_t refresh_interval_ns() const { return refresh_interval_; }
  // The times read back are those of the display (Timing or Wayland), not of a mere poll (Wait).
  bool dated() const {
    return level_ == PresentLevel::Timing || level_ == PresentLevel::TimingAbsolute ||
           level_ == PresentLevel::Wayland;
  }
  // Fixed refresh rate stated by the swapchain (interval = duration) or by the compositor (non-zero refresh
  // and vblank); false in VRR or as long as nothing is said.
  bool fixed_refresh() const { return refresh_state() == RefreshState::Fixed; }
  // The refresh rate's state: present timing, or the last wp_presentation feedback, which does not tell an
  // unknown refresh from VRR and only says Fixed for a frame that left at the vblank of a given period
  // (wayland_refresh_state).
  RefreshState refresh_state() const {
    if (level_ == PresentLevel::Wayland) return wayland_state_;
    if (level_ != PresentLevel::Timing && level_ != PresentLevel::TimingAbsolute)
      return RefreshState::Unknown;
    return vrr_state(refresh_duration_, refresh_interval_);
  }
  // True once after each change of refresh_state() (read again at the properties counter).
  bool take_refresh_change() { return std::exchange(refresh_changed_, false); }
  // <stats>.screen.tsv: each wp_presentation feedback (Wayland level) is written there, one line per frame.
  void record_stamps(const std::filesystem::path& file);

 private:
  struct Api;
  void new_swapchain(VkSwapchainKHR swapchain, std::int64_t now_us);
  void read_properties(VkSwapchainKHR swapchain);
  void choose_domain(VkSwapchainKHR swapchain);
  void calibrate(VkSwapchainKHR swapchain, std::int64_t now_us);
  void read_back(VkSwapchainKHR swapchain, std::int64_t now_us);
  std::int64_t host_us_of(VkTimeDomainKHR domain, std::uint64_t time, std::int64_t now_us);
  std::uint64_t target_time(std::int64_t target_us) const;
  void poll_wait(VkSwapchainKHR swapchain, std::int64_t now_us);
  void accept(std::uint64_t id, std::int64_t visible_us, bool dated);
  void read_wayland();
  void fall_back(std::string_view why);
  void drop_if_silent();
  bool wants_timing(bool timing) const;

  pl_vulkan vk_;
  PresentLevel level_;
  PresentCaps caps_;
  std::shared_ptr<spdlog::logger> channel_;
  std::unique_ptr<Api> api_;
  std::unique_ptr<WaylandPresentation> wayland_;
  std::vector<WaylandDone> wayland_done_;
  std::ofstream stamps_;
  std::uint64_t discarded_ = 0;  // discarded by the compositor (Wayland level)
  core::PresentLedger ledger_;
  core::TimeDomainMap domain_;
  core::VblankClock clock_;
  FeedbackRead read_;
  std::uint64_t recreations_ = UINT64_MAX;
  std::uint64_t properties_counter_ = UINT64_MAX;
  std::uint64_t domains_counter_ = UINT64_MAX;
  std::uint64_t domain_id_ = 0;
  int domain_kind_ = 0;        // VkTimeDomainKHR of the chosen domain
  bool local_domain_ = false;  // the swapchain's own domain, recalibrated by calibrated timestamps
  // Performance counter domain (Windows): its times in ticks rather than ns, learned from the first returned
  // time (host_stamp_in_ticks); unknown, no target time goes out.
  std::optional<bool> host_ticks_;
  std::uint32_t stage_ = 0;
  std::uint64_t refresh_duration_ = 0;
  std::uint64_t refresh_interval_ = 0;
  bool refresh_changed_ = false;
  RefreshState wayland_state_ = RefreshState::Unknown;  // the last wp_presentation feedback
  std::uint64_t last_id_ = 0;
  std::uint64_t queue_full_ = 0;
  pl_vulkan_present present_{};
  struct TimingStorage;
  std::unique_ptr<TimingStorage> timing_;
};

}  // namespace kirari::app::play
