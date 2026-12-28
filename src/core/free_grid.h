// "Free" grid of the output instants of a source pair (Fast mode, docs/interpolation.md).
//
// No factor, no uniform grid: for each pair (l, r), the instants t_k in (l.pts, r.pts] are chosen from the
// predicted clock and the measured service time:
//   t_0 = max(next deadline, last emitted instant + minimum spacing, predicted clock at the end of the
//   computation) t_{k+1} = t_k + max(minimum spacing, service time × margin)         while t < r.pts.
// An instant is never before the predicted clock (it would already be past when the frame appears); the last
// frame of the pair is the right source itself, which replaces the instant too close to it, or the instant
// that would fall past it (the source costs no inference). Everything is in
// µs of content time (pts): the phase carries over from one pair to the next (next deadline), without drift
// since each instant is an exact pts and not a frame count.
//
// The instants come out as CadenceStep (t = (t_k − l)/(r − l), exact in µs), like CadenceAccumulator: the gpu
// stage has a single grid to read.
#pragma once

#include <cstdint>
#include <expected>
#include <optional>

#include "core/cadence.h"

namespace kirari::core {

// Fixed-rate display, card that keeps up: how far from a vsync a source is still shown there as is.
inline constexpr std::int64_t kSourceReachUs = 3'000;

// What the player knows when preparing a pair, in µs of content time.
struct FreeInputs {
  // The pts that the frame submitted now will have when it appears on screen (master clock predicted at the
  // end of the computation + measured video delay). INT64_MIN: unknown clock, nothing bounds.
  std::int64_t ready_us = INT64_MIN;
  std::int64_t min_gap_us = 1;  // minimum spacing between two frames (period of the display or of the cap)
  std::int64_t step_us = 0;     // service time × margin; 0: unknown (two frames per pair)
  // The same before the minimum spacing bounds it: what a frame takes the card. 0: unknown. On a fixed-rate
  // display, it says whether the card keeps up (FreeGrid::source_reach).
  std::int64_t need_us = 0;
  // How many interpolated images the card makes per pair on average, for an engine whose pair has a step of
  // its own (FreeRate::created_per_pair). 0: the step alone plans. While the display takes more, every source
  // is shown as is, it costs nothing, and the images are spread between two sources.
  double created = 0.0;
  // The maximum number of instants in the pair that the engine accepts (1 to kMaxInstantsPerPair).
  std::size_t max_instants = kMaxInstantsPerPair;
  // Fixed-rate display (without VRR): the instants fall on the vsync grid, vsync_origin_us + k ×
  // vsync_period_us (content time, the pts where a frame must be to appear at a vsync). A frame thus never
  // appears between two vsyncs: the minimum spacing becomes the period, and a GPU that is too slow leaves the
  // frame held one more vsync. 0: VRR, no grid. The origin follows the session's choice rule: with the
  // measured vblank grid, the pts of an instant falls on the date of a vblank (VsyncPicker rounds to
  // nearest); without it, half a period after (choice by pts threshold).
  std::int64_t vsync_period_us = 0;
  std::int64_t vsync_origin_us = 0;
  // "Steady" pacing (play.toml interpolation.steady_pacing): on a fixed-rate display, the step is rounded to
  // a whole number of periods, with hysteresis (FreeGrid::kSteadyDown); a 6.4 ms step at 165 Hz becomes 12.1
  // ms at every frame instead of an irregular sequence of 6 and 12 ms. No effect while the step fits in one
  // period, nor with VRR. False: "Highest rate", the GPU's average step, aligned vsync by vsync.
  bool steady = false;
  std::int64_t source_reach_us = kSourceReachUs;  // the reach, in content time
};

class FreeGrid {
 public:
  // The next source, in presentation order.
  CadenceStep push(const SourceStamp& source, const FreeInputs& inputs);

  // The pair was not interpolated (cut, held drawing, missing engine): the grid restarts from the right
  // source, shown alone. Returns the pts to show it at: its own, or on a fixed-rate display that of its vsync
  // (nothing before the first source, or without a pts).
  std::optional<std::int64_t> resync();
  // The same when the right source repeats the left one, which nothing showed: the instants of a moving pair
  // stop before its source and count on the next pair to go on. It is shown at the first instant left to this
  // one, instead of a whole source later.
  std::optional<std::int64_t> resync_repeated();
  // Where the left source, which nothing showed either, still fits before the right one shown at right_us:
  // the same first instant. Nothing when they are too close.
  std::optional<std::int64_t> left_before(std::int64_t right_us) const;

  // A source skipped before computation, seek or plan change: the next source becomes the origin again.
  void reset();
  std::expected<void, Refusal> flush(std::uint32_t epoch);

  // The last pushed pair only has its source because the step wanted it: neither the predicted clock nor the
  // minimum spacing prevented an interpolated frame. Nothing then measures the service time the step is drawn
  // from (FreeRate::starved).
  bool starved() const { return starved_; }

  // Steady pacing: the number of periods only goes down if the step fits in one period less with this margin
  // (the measured step varies by a few percent from one pair to the next).
  static constexpr double kSteadyDown = 0.92;
  // The number of display periods between two frames with Steady pacing (1 outside the mode or without a
  // grid).
  int steady_periods() const { return periods_; }
  // Fixed-rate display: the card has time for an interpolated frame at every vsync (source_reach).
  bool keeps_up() const { return keeps_up_; }

 private:
  // Two sources that follow each other.
  struct Pair {
    SourceId left;
    std::int64_t g = 0;  // pts of the left source
    std::int64_t d = 0;  // pts of the right source
  };
  // How many interpolated images the pair gets of FreeInputs::created, whose fraction carries over from one
  // pair to the next; nothing: the step plans it.
  std::optional<std::size_t> counted(std::int64_t gap, const FreeInputs& inputs, std::int64_t vsync,
                                     std::int64_t min_gap);
  // The pair on `count` images spread before its source, itself shown as is (FreeInputs::created).
  CadenceStep push_counted(const Pair& pair, const SourceStamp& source, std::size_t count,
                           const FreeInputs& inputs, std::int64_t vsync, std::int64_t after_last);
  // The step of a pair: the service time, the instant limit and the minimum spacing; rounded with Steady
  // pacing.
  std::int64_t pair_step(std::int64_t gap, const FreeInputs& inputs, std::int64_t vsync,
                         std::int64_t min_gap);
  // Fixed-rate display: how far from a vsync the source is shown there as is instead of an interpolated
  // frame. Updates keeps_up_.
  std::int64_t source_reach(std::int64_t gap, const FreeInputs& inputs, std::int64_t vsync,
                            std::int64_t min_gap);
  // The step rounded to a whole number of periods, with the hysteresis; updates periods_.
  std::int64_t steady_step(std::int64_t step, std::int64_t vsync);
  CadenceStep origin(const SourceStamp& source, GridEvent event, const FreeInputs& inputs);
  // The (left_, source) pair; without a pair (stale or new epoch, missing or decreasing pts), the step to
  // return.
  std::expected<Pair, CadenceStep> pair_with(const SourceStamp& source, const FreeInputs& inputs);

  std::optional<SourceStamp> left_;
  std::optional<std::int64_t> next_due_;      // where the next instant would fall, at the current step
  std::optional<std::int64_t> last_emitted_;  // last emitted pts
  std::optional<std::int64_t> alone_;         // where left_ is shown without the instants of its pair
  std::optional<std::int64_t> first_;         // the first instant its pair could have, whatever the step
  std::int64_t spacing_ = 0;                  // the minimum spacing of its pair
  std::uint32_t epoch_ = 0;
  bool started_ = false;
  bool starved_ = false;
  int periods_ = 1;
  bool keeps_up_ = false;
  double credit_ = 0.0;  // FreeInputs::created: the fraction of an image the pairs before left
};

}  // namespace kirari::core
