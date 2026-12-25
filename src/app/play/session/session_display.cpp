// The session and the screen: period and display delay, speed locked onto the refresh rate.
#include <algorithm>
#include <cmath>

#include "app/play/session/session.h"
#include "core/pacing.h"

namespace kirari::app::play {
namespace {

// Screen period assumed as long as no close presentation bounds it: 60 Hz.
constexpr std::int64_t kAssumedPeriodUs = 16'667;
// An acquisition that waits more than a quarter of a period found the screen's queue full; the share of these
// waits is smoothed over about ten presentations. The queue is taken as full above 0.6 and becomes free again
// under 0.4.
constexpr double kQueueFillSmoothing = 0.1;
constexpr double kQueueFullAbove = 0.6;
constexpr double kQueueFreeBelow = 0.4;
// A measured period does not go below that of a 1,000 Hz screen; a close presentation (interface, redone
// presentation) would make it drop to a few hundred µs for 240 presentations.
constexpr std::int64_t kShortestPeriodUs = 1'000;

}  // namespace

// Measured for want of better: presentation is on demand, so each interval is a multiple of the period (six
// at 24 fps on 144 Hz, hundreds before the first frame) and the shortest of the last ones bounds it. The
// median would give the content's cadence: the next frame would become due one frame period too early and
// frames would go out in pairs.
std::int64_t Session::display_period() const {
  if (config_.display_period_us > 0) return config_.display_period_us;
  const std::int64_t shortest = stats_.present_interval.percentile(0);
  return shortest > 0 ? std::clamp(shortest, kShortestPeriodUs, kAssumedPeriodUs) : kAssumedPeriodUs;
}

// Imposed by the setting, or estimated: the screen's queue has room, the frame goes out after its render and
// appears at the next vsync (half a period later on average); queue full, the depth − 1 frames already queued
// go first.
std::int64_t Session::display_delay_us(std::int64_t period) const {
  if (config_.video_latency_us > 0) return config_.video_latency_us;
  // Windowed, the compositor keeps the image one more frame before the screen.
  const std::int64_t compositor = composited_ ? period : 0;
  if (queue_full_)
    return std::int64_t{std::max(config_.swapchain_depth - 1, 0)} * period + period / 2 + compositor;
  // The first render compiles the shaders: alone, it says nothing of the next ones. Taken as their delay, it
  // called for the frame that far ahead, and the chain (visible_delay_us) skipped those before it.
  const std::int64_t render = stats_.render.count() > 1 ? stats_.render.median() : 0;
  return render + period / 2 + compositor;
}

std::int64_t Session::appear_delay_us(std::int64_t period) const {
  return std::max<std::int64_t>(display_delay_us(period) - period / 2, 0);
}

void Session::note_queue_wait(std::int64_t acquire_us, std::int64_t period) {
  if (period <= 0) return;
  const double waited = acquire_us > std::max(period / 4, kAcquireBlockedUs) ? 1.0 : 0.0;
  queue_fill_ += kQueueFillSmoothing * (waited - queue_fill_);
  if (queue_fill_ > kQueueFullAbove) queue_full_ = true;
  if (queue_fill_ < kQueueFreeBelow) queue_full_ = false;
}

void Session::set_display(std::int64_t period_us, double hz) {
  // The frequency measured by presentation feedback: 164.78 Hz and not the announced 165, the 0.13 % gap
  // exceeding the sync's bound (pacing.h). Same mode within 2 %; within 0.002 Hz, the frequency already kept
  // stays (no speed requested again at each reading).
  if (const auto grid = screen_.vblank_grid(); grid && grid->period_us > 0.0 && hz > 0.0) {
    const double measured = 1e6 / grid->period_us;
    if (std::abs(measured - hz) < hz * 0.02) {
      const bool same = config_.display_hz > 0.0 && std::abs(measured - config_.display_hz) < 0.002;
      hz = same ? config_.display_hz : measured;
      period_us = same ? config_.display_period_us : std::llround(grid->period_us);
    }
  }
  if (period_us == config_.display_period_us && hz == config_.display_hz) return;
  // Another mode or another screen (not the same within measurement accuracy): the phase starts again.
  if (config_.display_hz <= 0.0 || std::abs(hz - config_.display_hz) > config_.display_hz * 0.001)
    phase_trim_.reset();
  config_.display_period_us = period_us;
  config_.display_hz = hz;
  follow_display();
}

void Session::follow_display() {
  double speed = 1.0;
  std::optional<double> lock;
  if (config_.display_sync && config_.extra != nullptr) {
    const double hz = config_.display_hz > 0.0        ? config_.display_hz
                      : config_.display_period_us > 0 ? 1e6 / static_cast<double>(config_.display_period_us)
                                                      : 0.0;
    lock = core::vsync_lock(hz, config_.extra->output_fps());
  }
  // Locked onto the frequency: the phase catches up with what the frequency measurement leaves. Without a
  // lock, the phase correction starts again from zero.
  speed_locked_ = lock.has_value();
  if (lock) speed = *lock + phase_trim_.trim();
  if (!lock) phase_trim_.reset();
  if (speed == speed_) return;
  if (stages_.set_speed(speed)) speed_ = speed;  // audio box full: requested again at the next round
}

}  // namespace kirari::app::play
