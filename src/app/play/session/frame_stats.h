// Presentation measurements for the OSD and the report: time per frame (gap between two presentations of new
// frames), composition time, skipped frames, and smoothness as seen from the screen: new frames per second,
// missed frames, lag behind the clock.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "app/play/session/tally.h"
#include "core/frame.h"

namespace kirari::app::play {

// Sliding window of durations, in microseconds, without allocation after construction.
class Window {
 public:
  static constexpr std::size_t kSize = 240;  // 10 s at 24 fps
  void add(std::int64_t us);
  std::size_t count() const { return count_; }
  std::int64_t latest() const { return count_ == 0 ? 0 : values_[(next_ + kSize - 1) % kSize]; }
  // The i-th value starting from the most recent (0), for the OSD graph; i < count().
  std::int64_t back(std::size_t i) const { return values_[(next_ + kSize - 1 - i % kSize) % kSize]; }
  std::int64_t median() const;
  std::int64_t percentile(int percent) const;  // 0 to 100
  double stddev() const;
  double mean() const;

 private:
  std::array<std::int64_t, kSize> values_{};
  std::size_t next_ = 0;
  std::size_t count_ = 0;
  // The sorted copy, redone at the first percentile after an add(); the median and the percentiles of the
  // same round read it without sorting again.
  mutable std::array<std::int64_t, kSize> sorted_{};
  mutable bool sorted_valid_ = false;
};

// The frames lost, from the two counters below: a skipped frame (dropped) also leaves a hole in the pts
// (missing), and counts once.
constexpr std::int64_t lost_frames(std::int64_t missing, std::int64_t dropped) {
  return std::max(missing, dropped);
}

struct FrameStats {
  std::int64_t presents = 0;    // presentations, redraws included
  std::int64_t new_frames = 0;  // new frames shown
  std::int64_t dropped = 0;     // frames that arrived too late, never shown
  // of which already written at an earlier round: lost by the display, not by the GPU (cadence_watch.h)
  std::int64_t dropped_ready = 0;
  std::int64_t stale = 0;          // frames of a past epoch (seek), thrown away
  std::int64_t subtitle_gaps = 0;  // presentations without subtitles while answers were waiting
  Window frame_interval;           // between two new frames
  Window present_interval;         // between two presentations: multiples of the period in FIFO
  Window render;                   // composition and submission
  std::int64_t last_new_present_us = 0;
  std::int64_t last_present_us = 0;
  // Expected frames never shown, according to the pts gap between two new frames: skipped at presentation, or
  // never produced (pair not interpolated, GPU late). What "dropped" does not see when the GPU barely keeps
  // up: the queue stays empty and the screen keeps the frame.
  std::int64_t missing = 0;
  // Instants deliberately left without a frame (scene cuts, held drawings): not misses.
  std::int64_t uninterpolated = 0;
  // Motion alone: the new frames whose pts gap does not end a pair left on purpose, and the sum of these
  // gaps. In Fast mode, a held drawing is scheduled (no missed instant): without this count, the average
  // cadence mixes the frame that does not change with the one the GPU could not make.
  std::int64_t moving_frames = 0;
  std::int64_t moving_us = 0;
  Window lag;  // lag of new frames behind the clock at their presentation, ≥ 0
  // The same measurements over the whole playback, for the bench and the final summary: the Windows only see
  // the last 240 values.
  Tally all_interval;
  Tally all_render;
  Tally all_lag;
  // Delay from an interface change (mouse, menu, keyboard) to its presentation (overlay_hold.h).
  Window ui_wait;
  // Held instants per second, read again every second: the new frames, plus the instants left without a frame
  // on purpose (held drawing, cut), which the screen covers by keeping the frame. Without them, a scene with
  // held drawings showed 5 to 7 fps without losing anything. An instant the GPU could not make does not
  // count.
  double shown_fps = 0.0;
  std::int64_t last_new_pts_us = kNoPts;  // pts of the last new frame; kNoPts after a seek
  std::int64_t fps_since_us = 0;
  std::int64_t fps_frames = 0;
  std::int64_t fps_held = 0;  // instants left on purpose since fps_since_us (paced)
  // While paused: presentations (interface, frame stepping) count neither in the fps nor in the gaps between
  // new frames; without it, resuming mixed the pause's duration into the cadence.
  bool held = false;

  // A presentation: render_us of composition, present_us host instant, fresh if the frame is new; period_us,
  // the screen's period (0: unknown), bounds the counter.
  void presented(std::int64_t render_us, std::int64_t present_us, bool fresh, std::int64_t period_us = 0);
  // A new frame with pts pts_us presented lag_us after its clock instant; period_us: the expected period
  // between two frames (0: unknown, nothing is counted as missing). on_purpose: the pair that ends on it was
  // left without interpolation on purpose (RingFrame::uninterpolated), the gap then counts in uninterpolated.
  // planned_gap_us (Fast mode, RingFrame::planned_gap_us): the gap the producer wanted since the previous
  // instant; when known, it replaces the period, and only a scheduled instant that did not appear (thrown
  // away late, skipped before computation) counts as missed.
  void paced(std::int64_t pts_us, std::int64_t lag_us, std::int64_t period_us, bool on_purpose = false,
             std::int64_t planned_gap_us = 0);
  // The seek or the resume of a new epoch: the next pts gap is not a miss, nor is waiting for the first frame
  // a cadence gap (restart_window).
  void restart_pacing();
  // The fps window and the gaps between presentations start again from the next frame: after a pause or a
  // seek, the time without a frame is not slowness.
  void restart_window();
  // The pause set (held) or lifted; lifted, the window starts again.
  void hold(bool on);
  // The counts and the whole-playback measurements start again from here, the pacing state kept: what
  // follows a benchmark run's warm-up (SessionConfig::measure_after_us).
  void restart_measure();
};

// "41.7 ms": milliseconds with one decimal, with the interface's decimal separator (i18n::decimal_point).
std::string format_ms(std::int64_t us);
// "59.9": frames per second with one decimal, with the interface's decimal separator.
std::string format_fps(double fps);
// "01:23:45.678": media position.
std::string format_position(std::int64_t us);

}  // namespace kirari::app::play
