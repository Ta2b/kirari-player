// The high cadence (165 fps on a 165 Hz screen, docs/interpolation.md): what holds back Fast mode when the
// GPU keeps up. Reference measurement (RTX 4070 Ti, QD-OLED 165 Hz VRR, RIFE 4.25 alone): a ceiling around
// 107 fps with 3.8 ms of GPU per created frame, so computation is not the limit.
//
// - Losses on the screen versus losses of the GPU. A frame skipped on the screen although it was written
//   before becoming due is not late (ReadySeen): a more recent one became due before main showed it (loop
//   round too long, acquisition waiting for the screen, clock jitter at the screen's own frequency). Counted
//   as a frame the GPU did not deliver, it would widen Fast mode's gap (×1.12 per frame, up to ×2): at 165
//   Hz, a few display losses per second would be enough to keep the back-pressure high and the cadence around
//   110 fps. They are therefore counted apart and left out of the back-pressure (--display-loss-pressure puts
//   them back in).
//
// - The swapchain's presentation mode (--swap-mode, a --debug tool): FIFO is the default; mailbox, immediate
//   and relaxed (relaxed FIFO) serve diagnosis only. libplacebo falls back to FIFO if the surface does not
//   offer it, and says so in the log.
//
// - The margin under a VRR screen's maximum (--vrr-margin, a --debug tool, 1 % by default).
//
// - An end-of-session line says what bounded the cadence: the screen, the service time or the back-pressure.
//
// - Pause is a suspension like any other: on resume, the GPU comes back from its idle clocks and the ring
//   fills again. Log of a real playback (RTX 4070 Ti, CUDA, TFix + SPAN + RIFE 4.25, 165 Hz): after each
//   resume, pressure ×1.6 to ×2.00, scheduled gap from 22 to 157 ms and 6 to 36 fps scheduled for 5 to 15 s.
//   Resuming restarts Fast mode's settling (FreeRate::settle) and the kQuietTailUs tail.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "core/free_rate.h"

namespace kirari::app::play {

class LiveSettings;
struct FrameStats;

enum class SwapMode : std::uint8_t { Fifo, Mailbox, Immediate, Relaxed };

constexpr std::optional<SwapMode> parse_swap_mode(std::string_view text) {
  if (text == "fifo") return SwapMode::Fifo;
  if (text == "mailbox") return SwapMode::Mailbox;
  if (text == "immediate") return SwapMode::Immediate;
  if (text == "relaxed") return SwapMode::Relaxed;
  return std::nullopt;
}

constexpr std::string_view name(SwapMode mode) {
  switch (mode) {
    case SwapMode::Fifo:
      return "fifo";
    case SwapMode::Mailbox:
      return "mailbox";
    case SwapMode::Immediate:
      return "immediate";
    case SwapMode::Relaxed:
      return "relaxed";
  }
  return "fifo";
}

// The time each frame of the ring was seen written (the screen watcher, otherwise the main round that saw
// it), for the last frames received. A skipped frame written before becoming due is a display loss, even if
// only seen at that round: a blocked main round (acquisition, composition) does not hand it to the GPU. A
// frame is recognised by its ring generation, its slot and its semaphore value: a ring recreated during the
// session starts again from values already seen.
class ReadySeen {
 public:
  struct Key {
    std::uint32_t generation = 0;
    std::uint32_t slot = 0;
    std::uint64_t value = 0;
    friend bool operator==(const Key&, const Key&) = default;
  };
  void note(const Key& key, std::int64_t written_us);
  // True if the frame was written at due_us or before.
  bool before(const Key& key, std::int64_t due_us) const;

 private:
  struct Entry {
    Key key;
    std::int64_t written_us = 0;
    bool used = false;
  };
  std::array<Entry, 32> entries_{};
  std::size_t next_ = 0;
};

// The FrameStats counters the cadence reads.
struct LossCounts {
  std::int64_t missing = 0;        // holes in the pts
  std::int64_t dropped = 0;        // skipped at presentation
  std::int64_t dropped_ready = 0;  // of which written before being due: lost by the display
};

// The losses that widen Fast mode's gap, between two records (deltas). A skipped frame also leaves a hole in
// the pts: the display's are taken out of both counts, unless display_counts.
constexpr std::int64_t pressure_losses(const LossCounts& delta, bool display_counts) {
  const std::int64_t display = display_counts ? 0 : delta.dropped_ready;
  const std::int64_t missing = delta.missing - display;
  const std::int64_t dropped = delta.dropped - display;
  return std::max<std::int64_t>({missing, dropped, 0});
}

// After an interpolation suspension, the time for the frames from before the resume to leave the ring.
inline constexpr std::int64_t kQuietTailUs = 500'000;

struct CadenceOptions {
  SwapMode swap_mode = SwapMode::Fifo;
  bool display_loss_pressure = false;  // --display-loss-pressure: display losses counted
  double vrr_margin_pct = 1.0;         // --vrr-margin
};

class CadenceWatch {
 public:
  explicit CadenceWatch(const CadenceOptions& options) : options_(options) {}

  // Fast mode's losses since the previous record, from FrameStats' totals. counted false: interpolation was
  // suspended (window hidden, interface first), the frames it did not make are not losses; the record moves
  // on anyway.
  std::int64_t take_losses(const LossCounts& totals, bool counted = true);
  // Do this record's losses count? Not during a suspension (quiet), nor for kQuietTailUs after it.
  bool counted(bool quiet, std::int64_t now_us);
  // At each round of main's loop: while paused, losses do not count; on resume, neither they nor the service
  // time count while the chain restarts (LiveSettings::auto_settle).
  void follow_pause(bool paused, LiveSettings& live, std::int64_t now_us);
  // A Fast mode record (active: the mode is running), at the pace of the screen's sampling.
  void sample(bool active, const core::FreeInfo& info, std::int64_t min_gap_us);
  // Main's record: the losses to give Fast mode (LiveSettings::free_missed), then its cadence.
  void poll(LiveSettings& live, const FrameStats& shown, std::int64_t now_us);
  // Motion alone, FrameStats totals (moving_frames, moving_us): the cadence outside cuts and held drawings,
  // the one the 165 fps gate judges.
  void motion(std::int64_t frames, std::int64_t pts_us) {
    moving_frames_ = frames;
    moving_us_ = pts_us;
  }
  // The end-of-session line.
  std::string summary() const;

 private:
  CadenceOptions options_;
  LossCounts seen_;
  std::int64_t quiet_until_us_ = 0;  // end of the suspension, plus the time for the ring to empty
  bool paused_ = false;              // the pause seen at the previous round
  std::int64_t gpu_losses_ = 0;
  std::int64_t display_losses_ = 0;
  int samples_ = 0;
  int screen_bound_ = 0;    // the scheduled gap is the minimal gap: the screen bounds
  int service_bound_ = 0;   // the service time × 1.10 exceeds the minimal gap: the GPU bounds
  int pressure_bound_ = 0;  // only the back-pressure exceeds it
  double fps_sum_ = 0.0;
  double step_sum_ = 0.0;
  double service_sum_ = 0.0;
  double pressure_sum_ = 0.0;
  double pressure_max_ = 1.0;
  std::int64_t min_gap_us_ = 0;
  std::int64_t moving_frames_ = 0;
  std::int64_t moving_us_ = 0;
};

}  // namespace kirari::app::play
