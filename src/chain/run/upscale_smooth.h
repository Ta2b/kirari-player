// Smooth in the gpu stage (the menu's "Smooth held drawings", play.toml interpolation.smooth_held_drawings;
// --smooth-drawings for a run): a drawing held over two to six sources (a, then its copies) followed by a new
// drawing b blends into a single motion from a to b, instead of staying frozen and then jumping. Each leading
// pair of the hold (a copy, the next one) interpolates a → b at u = (k + t) / n, the held copy itself
// included, at u = (k + 1) / n; the last pair (last copy, b) resumes at u = (n - 1 + t) / n (rife_plan.h,
// smooth_hold_u). b is read ahead: the next frame after the first copy for a hold of two sources (LookAhead),
// further otherwise, the stage waiting kSmoothMaxHold - 1 frames behind the head (frames_ahead). A cut, a
// missing frame or a longer hold keep the source pace. The idea comes from TheAnimeScripter's
// --smooth_dedup; none of its code.
#pragma once

#include <array>
#include <cstdint>
#include <expected>

#include "chain/run/rife_plan.h"
#include "chain/run/upscale_ahead.h"
#include "chain/run/upscale_pairs.h"
#include "chain/run/upscale_shared.h"
#include "chain/run/upscale_temporal.h"
#include "core/frame.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

class SmoothHold {
 public:
  SmoothHold(StageShared& shared, TemporalIngest& ingest, LookAhead& ahead, const PairJudge& pairs)
      : shared_(shared), ingest_(ingest), ahead_(ahead), pairs_(pairs) {}
  std::expected<void, Refusal> allocate();

  // The current hold moves to the next pair, or stops (epoch, cut, grid); before decide. True if it stopped.
  bool advance(const DecodedFrame& frame, const PairFacts& facts, bool on_grid);
  // Does a hold start at this pair? before_held: the previous pair was already holding its drawing.
  std::expected<void, Refusal> decide(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                      const PairFacts& facts, bool on_grid, bool before_held);

  // A leading pair goes from the held copy toward b, read ahead.
  bool leading() const { return leading_; }
  // The hold that the current pair belongs to, its last pair included: a number of its own; 0: none.
  std::uint64_t blended() const { return leading_ || closing_ ? hold_number_ : 0; }
  // The position of the pair's instant t in the motion of the hold; t itself outside a hold.
  double instant(double t) const { return leading_ || closing_ ? smooth_hold_u(t, rank_, hold_) : t; }
  // What the pair's motion goes toward: b on a leading pair, the current frame otherwise.
  const WorkFrame& right() const { return leading_ ? b_frame() : frames_.now(); }
  const SourceAt& right_at() const { return leading_ ? b_ : frames_.head; }
  bool right_debanded() const {
    if (!leading_) return frames_.head.debanded;
    return far_ ? far_debanded_ : ahead_.debanded();
  }
  void log() const;

 private:
  void stop();
  // The hold lasts more than two sources: b is searched behind the next frame, each frame measured against
  // the current copy; its length (3 to kSmoothMaxHold), or 0: cut, missing frame, longer hold.
  std::expected<std::uint32_t, Refusal> find_b(const DecodedFrame& frame, const gpu::IngestSpec& spec);
  const WorkFrame& b_frame() const { return far_ ? far_frame_ : ahead_.frame(); }

  StageShared& shared_;
  const UpscaleSetup& setup_ = shared_.setup;
  const SourceFrames& frames_ = shared_.frames;
  TemporalIngest& ingest_;
  LookAhead& ahead_;
  const PairJudge& pairs_;
  bool leading_ = false;
  bool closing_ = false;    // the last pair: the pair itself, its instants taken at rank_
  std::uint32_t rank_ = 0;  // the current pair in the hold: 0 to hold_ - 1
  std::uint32_t hold_ = 0;  // the sources of the blended hold; 0: none
  std::uint64_t hold_number_ = 0;
  SourceAt b_;
  bool far_ = false;  // b in far_frame_ (hold of three sources or more)
  WorkFrame far_frame_;
  bool far_debanded_ = false;
  std::array<std::uint64_t, kSmoothMaxHold + 1> holds_{};  // blended holds, by length
};

}  // namespace kirari::app::play
