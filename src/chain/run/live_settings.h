// Settings that main changes during playback and that the gpu thread reads at each frame (RIFE factor,
// downscaling filter), the RIFE counters that main reads for the statistics, and the register of the pairs
// where Fast mode measures its service cost. Everything is atomic or under a short lock: neither main nor gpu
// waits for the other longer than copying a setting.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "chain/plan/chain_settings.h"
#include "chain/plan/cut_book.h"
#include "chain/plan/shot_plan.h"
#include "chain/run/frame_latency.h"
#include "chain/run/motion_tally.h"
#include "chain/run/pair_marks.h"
#include "core/free_rate.h"
#include "core/vblank_clock.h"
#include "core/vsync_phase.h"
#include "gpu/kernel_ops.h"
#include "media/live_scenes.h"

namespace kirari::app::play {

// What the frame of a Fast mode pair reduced to one is worth (core/free_rate.h), from the start or once its
// other frames are dropped (LiveSettings::auto_unexpect).
enum class LonePair : std::uint8_t {
  Source,        // the source, or the copy of a pose: says nothing
  Interpolated,  // an interpolated frame, the pair has no source: its cost is measured
  Starved,       // the source of an interpolated pair where the spacing left only it
};

struct RifeCounts {
  std::uint64_t pairs = 0;
  std::uint64_t interpolated = 0;
  std::uint64_t cuts = 0;
  std::uint64_t held = 0;
  std::uint64_t late = 0;  // not interpolated to catch up with the clock
};

// The downscaling filter of the ingestion kernel for a menu choice. Spline36: AnimeJaNai's (3 lobes);
// Bicubic: B = 1, C = 0, like libplacebo's and mpv's "bicubic"; Mitchell: B = C = 1/3; Catmull-Rom: B = 0, C
// = 1/2; Hermite: B = C = 0.
inline gpu::Reduction reduction_of(Downscale filter) {
  switch (filter) {
    case Downscale::Area:
      return {};
    case Downscale::Spline36:
      return {.kind = gpu::ReduceKind::Spline36};
    case Downscale::Bilinear:
      return {.kind = gpu::ReduceKind::Triangle};
    case Downscale::Bicubic:
      return {.kind = gpu::ReduceKind::Cubic, .b = 1.0F, .c = 0.0F};
    case Downscale::Mitchell:
      return {.kind = gpu::ReduceKind::Cubic, .b = 1.0F / 3.0F, .c = 1.0F / 3.0F};
    case Downscale::CatmullRom:
      return {.kind = gpu::ReduceKind::Cubic, .b = 0.0F, .c = 0.5F};
    case Downscale::Hermite:  // cubic B = C = 0: sharp and without halo, for animation
      return {.kind = gpu::ReduceKind::Cubic, .b = 0.0F, .c = 0.0F};
  }
  return {};
}

class LiveSettings {
 public:
  LiveSettings() = default;

  // The shot cuts of the pre-analysis (cut_book.h): main writes, the GPU thread reads.
  CutBook& cuts() { return cut_book_; }
  const CutBook& cuts() const { return cut_book_; }
  // Shot-by-shot Auto (shot_plan.h, --shot-plan): main sets the shots, the GPU thread reads their choices.
  ShotPlanBook& shot_plan() { return shot_plan_; }
  const ShotPlanBook& shot_plan() const { return shot_plan_; }
  // ×num/den; num ≤ den: no interpolation (the engine stays loaded). Both terms in a single atomic: never one
  // without the other.
  void set_rife_factor(Factor factor) {
    rife_factor_.store((static_cast<std::uint32_t>(std::max(factor.num, 0)) << 8U) |
                       static_cast<std::uint32_t>(std::clamp(factor.den, 1, 255)));
  }
  Factor rife_factor() const {
    const std::uint32_t packed = rife_factor_.load();
    return {.num = static_cast<int>(packed >> 8U), .den = static_cast<int>(packed & 0xffU)};
  }

  // --- Fast mode measurement ---

  // Seek, epoch jump, (re)load: Auto's measurement starts over.
  void auto_settle(std::int64_t now_us) {
    const std::scoped_lock lock(mutex_);
    if (free_on_) free_.settle(now_us);
    restarts_.fetch_add(1, std::memory_order_relaxed);  // motion_cut.h: neither delay nor catch-up
  }
  // gpu: the pair of frame `id` creates `images` frames; `lead_us`: the wait for its measurements before
  // submission. main finds it through auto_written to derive the service cost from it. `heavy`: a pair in
  // strong motion (Fast mode: its cost is measured apart, core/free_rate.h). `lone`: what the pair is worth
  // if it only has one frame, or if only one is left (Fast mode). `created`: with a step of the pair's own
  // before its first image (GMFSS), how many of the frames are interpolated; -1 without one.
  void auto_expect(std::uint32_t id, int images, std::int64_t lead_us, bool heavy = false,
                   LonePair lone = LonePair::Source, int created = -1) {
    const std::scoped_lock lock(mutex_);
    if (!free_on_) return;
    ledger_[ledger_next_++ % ledger_.size()] = Expected{
        .id = id, .images = images, .created = created, .lead_us = lead_us, .heavy = heavy, .lone = lone};
  }
  // gpu: `count` frames of the pair of frame `id` will not be written (already on screen, or late). If the
  // others are all seen, the pair closes here. `source`: its source is one of them; what is left is then
  // interpolated, and measured even alone: a late card loses the sources first, and would no longer measure
  // anything.
  void auto_unexpect(std::uint32_t id, int count, bool source = false) {
    const std::scoped_lock lock(mutex_);
    if (!free_on_) return;
    for (Expected& e : ledger_) {
      if (e.id != id || e.images == 0) continue;
      e.images = std::max(e.images - count, 0);
      if (source) {
        e.lone = LonePair::Interpolated;
      } else if (e.created > 0) {
        e.created = std::max(e.created - count, 0);
      }
      if (e.images == 0) {
        e = Expected{};
      } else if (e.seen >= e.images) {
        close_expected(e, frame_done_us_);
      }
      return;
    }
  }
  // main: an output frame of the pair of frame `id` (RingFrame::pair) seen written. The last counted one
  // closes its measurement. repeated: a copy of a frame already computed, which advances the pair without
  // adding busy time.
  void auto_written(std::uint32_t id, std::int64_t submitted_us, std::int64_t done_us,
                    bool repeated = false) {
    const std::scoped_lock lock(mutex_);
    if (!free_on_) return;
    // The part of the submission-to-write interval beyond the last end already seen. Main can read writes
    // back in another order than the watcher: an older end must not put back into the service of the next one
    // an interval already counted.
    const std::int64_t service = std::max<std::int64_t>(done_us - std::max(submitted_us, frame_done_us_), 0);
    frame_done_us_ = std::max(frame_done_us_, done_us);
    for (Expected& e : ledger_) {
      if (e.id != id || e.images == 0) continue;
      if (repeated) {
        ++e.repeats;
      } else {
        if (e.busy_us == 0) e.first_us = service;
        e.busy_us += service;
      }
      // The last frame of the pair closes it, which is not necessarily the source.
      if (++e.seen >= e.images) close_expected(e, done_us);
      return;
    }
  }
  // The set factor: Auto does not change it, it chooses the instants (core/free_grid.h).
  Factor factor_now() const { return rife_factor(); }

  // Fast mode (core/free_rate.h, core/free_grid.h): instead of auto mode, never with it. `min_gap_us`: the
  // minimum spacing between two frames (period of the display or of the cap), in real time.
  void set_free(bool on, std::int64_t min_gap_us, std::int64_t now_us) {
    const std::scoped_lock lock(mutex_);
    if (on && !free_on_) free_.reset(now_us);
    free_on_ = on;
    free_.set_min_gap(min_gap_us);
  }
  bool free_active() const {
    const std::scoped_lock lock(mutex_);
    return free_on_;
  }
  // gpu: the frames planned by the prepared pair.
  void free_produced(int images, std::int64_t now_us) {
    const std::scoped_lock lock(mutex_);
    if (free_on_) free_.produced(images, now_us);
  }
  // main: frames skipped or missed on screen since the last call.
  void free_missed(std::int64_t now_us, std::int64_t lost) {
    const std::scoped_lock lock(mutex_);
    if (free_on_) free_.missed(now_us, lost);
  }
  // gpu: the gap between the sources of the next pair, in real time (0: unknown), before its spacing is read.
  void free_source_gap(std::int64_t gap_us) {
    const std::scoped_lock lock(mutex_);
    free_.set_source_gap(gap_us);
  }
  // gpu: the service spacing of the next pair, in real time (0: no measurement), and the minimum spacing.
  // `heavy`: the pair is announced in strong motion.
  std::pair<std::int64_t, std::int64_t> free_step(std::int64_t now_us, bool heavy = false) const {
    const std::scoped_lock lock(mutex_);
    return {free_.step_us(now_us, heavy), free_.min_gap_us()};
  }
  // gpu: what a frame of that pair takes the card, not bounded by the minimum spacing (0: no measurement).
  std::int64_t free_need(std::int64_t now_us, bool heavy = false) const {
    const std::scoped_lock lock(mutex_);
    return free_.need_us(now_us, heavy);
  }
  // gpu: how many interpolated images per pair, for an engine whose pair has a step of its own (0: none).
  double free_created(std::int64_t now_us) const {
    const std::scoped_lock lock(mutex_);
    return free_.created_per_pair(now_us);
  }
  // Fast mode without VRR: the instants fall on the vsyncs (core/free_grid.h). `period_us`: the display
  // period (0: VRR, no grid); main gives each new presentation (vsync_note) and the delay between the
  // presentation vsync and the display of the frame (Session::visible_delay_us).
  void set_vsync(std::int64_t period_us, std::int64_t visible_delay_us) {
    const std::scoped_lock lock(mutex_);
    vsync_.set_period(period_us);
    vsync_delay_us_ = visible_delay_us;
  }
  std::int64_t vsync_period_us() const {
    const std::scoped_lock lock(mutex_);
    return free_on_ ? vsync_.period_us() : 0;
  }
  // measured: the vblank grid from the presentation feedback (Screen::vblank_grid), which takes precedence
  // over the phase estimated from presentations. `vsync_us`: a vsync seen at this presentation
  // (ScreenTiming::vsync_us); 0: none, the estimated phase does not move.
  void vsync_note(std::int64_t vsync_us, std::optional<core::VblankGrid> measured = std::nullopt) {
    const std::scoped_lock lock(mutex_);
    if (free_on_ && vsync_us > 0) vsync_.note(vsync_us);
    measured_ = measured;
  }
  // gpu: the display period and a host instant where the frame chosen at the vsync closest to `host_us` is
  // the one whose pts falls right on the grid (period 0: no grid or unknown phase).
  struct VsyncGrid {
    std::int64_t period_us = 0;
    std::int64_t anchor_host_us = 0;
  };
  VsyncGrid vsync_grid(std::int64_t host_us) const {
    const std::scoped_lock lock(mutex_);
    if (!free_on_ || vsync_.period_us() <= 0) return {};
    if (measured_ && measured_->period_us > 0.0) {
      // The grid dates are display dates: the presentation delay is already in them. The session then chooses
      // by vblank number (VsyncPicker): the frame of a vblank is the one whose pts falls closest to its date.
      // The anchor is therefore the vblank itself, where rounding decides without hesitation; midway between
      // two vblanks, each instant would fall in the hysteresis band, and a jitter of more than 0.15 period
      // would aim at the same vblank twice (a skipped frame).
      const double index = std::round(measured_->index_of(static_cast<double>(host_us)));
      return {.period_us = std::llround(measured_->period_us),
              .anchor_host_us = std::llround(measured_->at(static_cast<std::int64_t>(index)))};
    }
    if (!vsync_.fresh(host_us)) return {};
    // Chosen half a period after its pts, displayed at the following vsync: pts = vsync + delay + period / 2.
    return {.period_us = vsync_.period_us(),
            .anchor_host_us = vsync_.nearest(host_us) + vsync_delay_us_ + vsync_.period_us() / 2};
  }
  core::FreeInfo free_info(std::int64_t now_us) const {
    const std::scoped_lock lock(mutex_);
    return free_.info(now_us);
  }

  // --- Settings read by gpu ---

  // Pair debugging (pair_marks.h), set by main from the Statistics menu: gpu then records each held or cut
  // pair. Off, the past records are erased.
  void set_pair_marks(bool on) {
    // Turned off before erasing. A record gpu was already adding when the flag dropped can still land after
    // the erase: debugging only, the next switch-off erases it.
    pair_marks_on_.store(on, std::memory_order_relaxed);
    if (!on) pair_marks_.clear();
  }
  bool pair_marks_on() const { return pair_marks_on_.load(std::memory_order_relaxed); }
  PairMarks& pair_marks() { return pair_marks_; }
  const PairMarks& pair_marks() const { return pair_marks_; }

  // Keep the poses (kernels/spec/poses.h), read by gpu at the start of each pair.
  void set_keep_poses(bool keep) { keep_poses_.store(keep); }
  bool keep_poses() const { return keep_poses_.load(); }
  // Steady pacing of Instant mode (PlaySettings::steady_pacing), read at each pair by the free grid.
  void set_steady_pacing(bool steady) { steady_pacing_.store(steady); }
  bool steady_pacing() const { return steady_pacing_.load(); }
  // Fewer RIFE passes on strong pairs (PlaySettings::strong_middle), read by gpu at each instant.
  void set_strong_middle(bool on) { strong_middle_.store(on); }
  bool strong_middle() const { return strong_middle_.load(); }

  void set_reduction(const gpu::Reduction& reduction) {
    const std::scoped_lock lock(mutex_);
    reduction_ = reduction;
  }
  gpu::Reduction reduction() const {
    const std::scoped_lock lock(mutex_);
    return reduction_;
  }

  // --- Counters and measurements ---

  // RIFE counters, written by gpu.
  void count_pair() { pairs_.fetch_add(1, std::memory_order_relaxed); }
  void count_interpolated() { interpolated_.fetch_add(1, std::memory_order_relaxed); }
  void count_cut() { cuts_.fetch_add(1, std::memory_order_relaxed); }
  void count_held() { held_.fetch_add(1, std::memory_order_relaxed); }
  void count_late() { late_.fetch_add(1, std::memory_order_relaxed); }
  // Source frames skipped by gpu before any computation, already past their turn (RingStage::passed).
  void count_skipped() { skipped_.fetch_add(1, std::memory_order_relaxed); }
  // "Turn off interpolation if the card cannot keep up" (motion_cut.h): a Fast mode pair that was to carry an
  // interpolated frame, then each one it really carries; seeks and epoch jumps (auto_settle). Written by gpu.
  void count_owed() { owed_.fetch_add(1, std::memory_order_relaxed); }
  void count_made() { made_.fetch_add(1, std::memory_order_relaxed); }
  MotionTally motion_tally() const {
    return MotionTally{.owed = owed_.load(std::memory_order_relaxed),
                       .made = made_.load(std::memory_order_relaxed),
                       .restarts = restarts_.load(std::memory_order_relaxed)};
  }
  std::uint64_t skipped() const { return skipped_.load(std::memory_order_relaxed); }
  // The window is not visible; the GPU thread does not interpolate.
  void set_hidden(bool hidden) { hidden_.store(hidden, std::memory_order_relaxed); }
  bool hidden() const { return hidden_.load(std::memory_order_relaxed); }
  // Interaction first (app/play/session/interaction_yield.h): resizing or a menu open on a struggling
  // playback; the GPU thread does not interpolate, as with a hidden window.
  void set_yield(bool yield) { yield_.store(yield, std::memory_order_relaxed); }
  bool yielding() const { return yield_.load(std::memory_order_relaxed); }
  // Nothing to interpolate: hidden window or interface first.
  bool quiet() const { return hidden() || yielding(); }
  // The grade runs on screen (set by main with it): gpu then debands the sources before SPAN, once per source
  // at its size, instead of the display doing it on each upscaled frame.
  void set_deband_source(bool on) { deband_source_.store(on, std::memory_order_relaxed); }
  bool deband_source() const { return deband_source_.load(std::memory_order_relaxed); }
  // The display puts the AV1 grain back (Film grain setting above 0): a held drawing is then written again at
  // each output, for its grain to move.
  void set_film_grain(bool on) { film_grain_.store(on, std::memory_order_relaxed); }
  bool film_grain() const { return film_grain_.load(std::memory_order_relaxed); }
  // Latency of the output frames, measured by main (Session), read by gpu.
  FrameLatency& latency() { return latency_; }
  const FrameLatency& latency() const { return latency_; }
  RifeCounts counts() const {
    return RifeCounts{.pairs = pairs_.load(std::memory_order_relaxed),
                      .interpolated = interpolated_.load(std::memory_order_relaxed),
                      .cuts = cuts_.load(std::memory_order_relaxed),
                      .held = held_.load(std::memory_order_relaxed),
                      .late = late_.load(std::memory_order_relaxed)};
  }

  // The scenes from the frame analysis at ingestion (analysis v2): gpu writes them, main reads them as long
  // as the shot pre-analysis does not know the frame.
  media::LiveScenes& scenes() { return scenes_; }
  const media::LiveScenes& scenes() const { return scenes_; }

 private:
  CutBook cut_book_;
  ShotPlanBook shot_plan_;
  media::LiveScenes scenes_;
  std::atomic<std::uint32_t> rife_factor_{1};  // ×0/1
  std::atomic<bool> keep_poses_{false};
  std::atomic<bool> steady_pacing_{false};
  std::atomic<bool> strong_middle_{false};
  std::atomic<bool> pair_marks_on_{false};
  PairMarks pair_marks_;
  std::atomic<bool> deband_source_{false};
  std::atomic<bool> film_grain_{false};
  std::atomic<bool> hidden_{false};
  std::atomic<bool> yield_{false};
  mutable std::mutex mutex_;
  gpu::Reduction reduction_;
  std::atomic<std::uint64_t> pairs_{0};
  std::atomic<std::uint64_t> interpolated_{0};
  std::atomic<std::uint64_t> cuts_{0};
  std::atomic<std::uint64_t> held_{0};
  std::atomic<std::uint64_t> late_{0};
  std::atomic<std::uint64_t> owed_{0};
  std::atomic<std::uint64_t> made_{0};
  std::atomic<std::uint64_t> restarts_{0};
  std::atomic<std::uint64_t> skipped_{0};
  FrameLatency latency_;
  bool free_on_ = false;
  core::VsyncPhase vsync_;
  std::int64_t vsync_delay_us_ = 0;
  std::optional<core::VblankGrid> measured_;
  core::FreeRate free_;
  std::int64_t frame_done_us_ = 0;
  struct Expected {
    std::uint32_t id = 0;
    int images = 0;             // 0: free slot
    int created = -1;           // of which interpolated, when the pair has a step of its own; -1 without one
    std::int64_t first_us = 0;  // the first frame's own time, that step included
    std::int64_t lead_us = 0;
    int seen = 0;              // frames seen written (Fast mode)
    int repeats = 0;           // of which copies, without computation
    std::int64_t busy_us = 0;  // own time of its frames, without the wait for a slot
    bool heavy = false;        // strong motion
    LonePair lone = LonePair::Source;
  };
  // Closes the measurement of a pair: its service cost, without the copies. Under the lock.
  void close_expected(Expected& e, std::int64_t done_us) {
    if (free_on_) {
      // A lone frame is only measured if it is interpolated; a pair starved by the spacing brings the
      // estimate down, which nothing would measure any more.
      const int made = e.images - e.repeats;
      if (e.created >= 0 && e.lone != LonePair::Starved) {
        if (e.created > 0 && e.repeats == 0)
          free_.pair_cost(made, e.created, e.busy_us + e.lead_us, e.first_us + e.lead_us, done_us);
      } else if (made >= 2 || (made == 1 && e.lone == LonePair::Interpolated)) {
        free_.cost(made, e.busy_us + e.lead_us, done_us, e.heavy);
      } else if (e.lone == LonePair::Starved) {
        free_.starved(done_us, e.heavy);
      }
    }
    e = Expected{};
  }
  std::array<Expected, 16> ledger_{};
  std::size_t ledger_next_ = 0;
};

// The interpolation choices that apply live, set at launch (playback, export).
inline void set_live_motion(LiveSettings& live, const ChainSettings& s) {
  live.set_keep_poses(poses_kept(s));
  live.set_steady_pacing(s.steady_pacing);
  live.set_strong_middle(s.strong_middle);
}

}  // namespace kirari::app::play
