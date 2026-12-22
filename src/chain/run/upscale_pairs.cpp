#include "chain/run/upscale_pairs.h"

#include "chain/run/pair_marks.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {
constexpr std::uint64_t kDisagreementsLogged = 100;  // disagreements written to the log, the first ones
}  // namespace

void PairJudge::judge(const DecodedFrame& frame, PairFacts& facts) {
  judge_cuts(frame, facts);
  count(facts);
  mark(frame, facts);
}

// The pre-analysis shots decide when they cover the pair; RIFE only reports, and only wins over "same shot"
// with an isolated cut (CutBurst, rife_plan.h).
void PairJudge::judge_cuts(const DecodedFrame& frame, PairFacts& facts) {
  if (!setup_.live || !frames_.previous || !facts.scores || frames_.previous->pts_us == kNoPts ||
      frame.pts_us == kNoPts)
    return;
  facts.known_cut = setup_.live->cuts().cut_between(frames_.previous->pts_us, frame.pts_us);
  facts.cut_burst = cut_burst_.after_cut(frames_.previous->pts_us);
  const bool measured = measured_cut(facts);
  cut_burst_.note(frames_.previous->pts_us, measured);
  if (!facts.known_cut || *facts.known_cut == measured) return;
  if (!*facts.known_cut && facts.cut_burst) ++burst_cuts_;  // "same shot" against a cut in a burst: dropped
  // The first ones in the log: enough to judge frame by frame which one is right.
  if (++cut_disagreements_ <= kDisagreementsLogged)
    log_channel("gpu")->info("cuts: disagreement {:.3f} s → {:.3f} s, shots: {}, RIFE: {} (score {:.3f})",
                             static_cast<double>(frames_.previous->pts_us) / 1e6,
                             static_cast<double>(frame.pts_us) / 1e6, *facts.known_cut ? "cut" : "shot",
                             *facts.known_cut ? "shot" : "cut", facts.scores->scene_score);
}

bool PairJudge::cut_between(const gpu::PairScores& scores, std::int64_t left_pts_us,
                            std::int64_t right_pts_us) const {
  PairFacts facts{.scores = scores, .useful_area = analysis_.useful_area()};
  if (setup_.live && left_pts_us != kNoPts && right_pts_us != kNoPts) {
    facts.known_cut = setup_.live->cuts().cut_between(left_pts_us, right_pts_us);
    facts.cut_burst = cut_burst_.after_cut(left_pts_us);
  }
  return pair_cut(facts);
}

void PairJudge::count(const PairFacts& facts) {
  // The counters only move for a pair that interpolates: at ×1 (SPAN alone, tiles), cuts and held drawings
  // without pairs gave the statistics ratios over nothing.
  if (facts.factor <= 1) return;
  ++pairs_;
  if (setup_.live) setup_.live->count_pair();
  if (pair_cut(facts)) {
    ++cuts_;
    if (setup_.live) setup_.live->count_cut();
  } else if (pair_held(facts)) {
    ++held_;
    if (setup_.live) setup_.live->count_held();
  }
}

void PairJudge::mark(const DecodedFrame& frame, const PairFacts& facts) const {
  if (setup_.live == nullptr || !setup_.live->pair_marks_on() || !facts.scores || !frames_.previous) return;
  const bool cut = pair_cut(facts);
  if (!cut && !pair_held(facts)) return;  // a moving pair: nothing to show
  if (frames_.previous->pts_us == kNoPts || frame.pts_us == kNoPts) return;
  const PairMark mark{.epoch = frame.epoch,
                      .from_us = frames_.previous->pts_us,
                      .to_us = frame.pts_us,
                      .verdict = cut ? PairVerdict::Cut : PairVerdict::Held,
                      .right = frame.id};
  setup_.live->pair_marks().add(mark);
  log_channel("gpu")->info("{}",
                           pair_mark_line(mark, *facts.scores, facts.known_cut, analysis_.useful_area()));
}

void PairJudge::log() const {
  if (!setup_.live || !setup_.live->cuts().active()) return;
  log_channel("gpu")->info(
      "cuts: {} disagreements between RIFE and the pre-analysis shots, {} RIFE cuts in a burst "
      "set aside",
      cut_disagreements_, burst_cuts_);
}

}  // namespace kirari::app::play
