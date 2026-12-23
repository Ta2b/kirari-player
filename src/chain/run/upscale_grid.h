// The outputs of each pair in the gpu stage (upscale_stage.h): the output grid (core/cadence.h: t = k/N for
// ×N; ×1.5 alternates t = 2/3, then t = 1/3 and the frame) or Fast mode's free grid (core/free_grid.h), its
// instants, those skipped for being late on the master clock, and what the pair is worth to the count of
// Fast mode.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string_view>

#include "chain/run/rife_plan.h"
#include "chain/run/upscale_shared.h"
#include "chain/run/upscale_smooth.h"
#include "core/cadence.h"
#include "core/frame.h"
#include "core/free_grid.h"
#include "core/types.h"

namespace kirari::app::play {

// The outputs of the current frame, in order: grid instants, t = 1 for the frame.
struct OutputPlan {
  struct Instant {
    float t = 1.0F;
    std::int64_t pts_us = 0;
    std::int64_t gap_us = 0;  // free Fast mode: the planned gap since the previous instant (RingFrame)
    core::Ratio in_pair{.num = 0,
                        .den = 1};  // the instant between its two sources, 0 at a source (RingFrame)
    bool left = false;  // the source before the pair, shown as is (t = 0) for lack of an instant of its own
  };
  std::array<Instant, core::kMaxInstantsPerPair> instants{};
  std::uint32_t outputs = 1;
  std::uint32_t intermediates = 0;  // those that are interpolated
  std::int64_t spacing_us = 0;      // outside Fast mode, between two of them (RingFrame::spacing_us)

  const Instant& at(std::uint32_t output) const {
    return instants[std::min<std::size_t>(output, instants.size() - 1)];
  }
  bool last(std::uint32_t output) const { return output + 1 >= outputs; }
};

class OutputGrid {
 public:
  OutputGrid(const StageShared& shared, const SmoothHold& smooth) : shared_(shared), smooth_(smooth) {}

  // --- The arriving frame ---

  // The factor asked now, 1 when nothing interpolates (hidden window, interface first); free: Fast mode, the
  // pair's grid comes from the predicted clock and the service time, not from the factor.
  struct Pace {
    Factor factor;
    bool free = false;
  };
  Pace pace() const;
  struct Step {
    bool free = false;
    bool on_grid = false;         // the pair has at least one intermediate instant
    std::uint32_t wanted = 1;     // ×N requested, rounded up (×1.5 counts as ×2); 1: no interpolation
    std::size_t late = 0;         // the leading intermediate instants skipped for being late
    bool all_late = false;        // and none remains
    std::int64_t spacing_us = 0;  // of the pair's outputs by its dates; 0: unknown, or Fast mode
    std::optional<core::CadenceStep> instants;
  };
  // The grid moves to frame. heavy: the pair is announced with strong motion, its gap in Fast mode is planned
  // on the heavy service time (core/free_rate.h).
  std::expected<Step, Refusal> advance(const DecodedFrame& frame, const Pace& pace, bool heavy);
  // What the stage decided of the pair.
  struct Pair {
    bool same_epoch = false;
    bool runs = false;       // it is interpolated; without it, the frame alone, and the grid restarts from it
    bool held = false;       // the frame repeats the source before it
    bool cut = false;        // it opens another shot
    bool left_shown = true;  // the source before it is on screen
  };
  // The outputs of the pair. Fast mode: the source before a pair left without interpolation comes first if
  // nothing showed it, or the frame takes its place if it repeats it (FreeGrid::resync_repeated).
  void plan(const DecodedFrame& frame, const Step& step, const Pair& pair);
  const OutputPlan& outputs() const { return plan_; }
  // Fast mode: the pair and its `written` frames announced to the service time, to the rate and to the count
  // of "Turn off interpolation if the card cannot keep up" (motion_cut.h). copied: the pair only writes b.
  void account(const DecodedFrame& frame, const PairFacts& facts, int written, std::int64_t lead_us,
               bool copied);
  // The output is written, or left because the screen already shows it: if the pair owed it, it is made. A
  // late one is not.
  void served(std::uint32_t output) const;

  // --- The master clock ---

  // The output's instant would be past when a frame submitted now appears.
  bool late(const DecodedFrame& frame, std::uint32_t output) const;
  // frame would never appear: next, the following one, will be past when it would be ready.
  bool overtaken(const DecodedFrame& frame, const DecodedFrame& next) const;
  // No intermediate instant of the pair that ends at after, the next frame, can still arrive in time.
  bool expired(const DecodedFrame& after) const;
  // Neither pair nor grid goes over what precedes the next frame.
  void restart();

  std::uint64_t interpolated() const { return interpolated_; }
  void log_late(std::string_view motion) const;

 private:
  std::expected<std::optional<core::CadenceStep>, Refusal> push(const DecodedFrame& frame, const Pace& pace);
  void skip_late(const DecodedFrame& frame, const Factor& factor, Step& step);
  std::int64_t spacing(const DecodedFrame& frame, const Pace& pace, bool on_grid) const;
  core::FreeInputs free_inputs(const DecodedFrame& frame) const;
  // The frame alone of its pair: the grid restarts from it, and says when it is shown (Fast mode on a
  // fixed-rate display: at a vsync).
  std::int64_t alone_at(const DecodedFrame& frame, const Step& step, const Pair& pair);
  // When to show the source before the pair, in front of the frame alone at alone_us; nothing: not owed, or
  // no room.
  std::optional<std::int64_t> left_at(const Step& step, const Pair& pair, std::int64_t alone_us) const;

  const StageShared& shared_;
  const UpscaleSetup& setup_ = shared_.setup;
  const SourceFrames& frames_ = shared_.frames;
  const SmoothHold& smooth_;
  std::optional<core::CadenceAccumulator> cadence_;
  Factor cadence_factor_;
  core::FreeGrid free_grid_;  // Fast mode: the instants grid instead of cadence_
  // Fast mode: the card, and not the drawing, left the pair only its source.
  bool behind_ = false;
  bool owes_ = false;  // the pair is counted by count_owed: so are its interpolated frames (served)
  bool heavy_ = false;
  OutputPlan plan_;
  // Free Fast mode: the pts of the last planned instant, written, skipped for being late or held; kNoPts
  // outside the mode, at the start of an epoch.
  std::int64_t planned_pts_ = kNoPts;
  std::uint64_t interpolated_ = 0;
  std::uint64_t late_pairs_ = 0;  // pairs whose instants are skipped to catch up with the clock
  std::uint64_t late_instants_ = 0;
};

}  // namespace kirari::app::play
