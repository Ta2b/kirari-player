// The verdict of the pair measurements in the gpu stage (upscale_stage.h): the cuts, where the pre-analysis
// shots decide when they cover the pair, the held drawings, and their counters.
#pragma once

#include <cstdint>

#include "chain/run/rife_plan.h"
#include "chain/run/source_frames.h"
#include "chain/run/upscale_analysis.h"
#include "chain/run/upscale_setup.h"
#include "core/frame.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

class PairJudge {
 public:
  PairJudge(const UpscaleSetup& setup, const SourceFrames& frames, const SourceAnalysis& analysis)
      : setup_(setup), frames_(frames), analysis_(analysis) {}
  // The pair (previous frame, frame), measured: what the shots and the burst of cuts say of it completes
  // facts, then it enters the counters (pairs, cuts, held drawings) and the pair marks.
  void judge(const DecodedFrame& frame, PairFacts& facts);
  // A cut between two frames measured outside the current pair (DistilDRBA's next frame and its bridge,
  // Smooth's lead): the same judgment, pre-analysis shots and score relative to the area outside black bars.
  // left_us, right_us: their instants among the shots (shot_us).
  bool cut_between(const gpu::PairScores& scores, std::int64_t left_us, std::int64_t right_us) const;

  std::uint64_t pairs() const { return pairs_; }
  std::uint64_t cuts() const { return cuts_; }
  std::uint64_t held() const { return held_; }
  void log() const;  // the disagreements between the measurement and the shots

 private:
  void judge_cuts(const DecodedFrame& frame, PairFacts& facts);
  void count(const PairFacts& facts);
  // Pair debugging (pair_marks.h): the pair held or cut, in the log (Stats).
  void mark(const DecodedFrame& frame, const PairFacts& facts) const;

  const UpscaleSetup& setup_;
  const SourceFrames& frames_;
  const SourceAnalysis& analysis_;
  CutBurst cut_burst_;  // the last cut measured in the epoch (rife_plan.h)
  std::uint64_t pairs_ = 0;
  std::uint64_t cuts_ = 0;
  std::uint64_t held_ = 0;
  std::uint64_t cut_disagreements_ = 0;
  std::uint64_t burst_cuts_ = 0;  // RIFE cuts in bursts discarded, the shots saying "same shot"
};

}  // namespace kirari::app::play
