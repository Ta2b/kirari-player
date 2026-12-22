// Savings of the gpu stage (upscale_stage.h) from one pair to the next.
//
// Measurements ahead: three working frames rotate without copying, the previous one and the current one
// (rgb_), and the next one (ahead_), ingested as soon as it waits behind the current frame (RingStage::next).
// Its measurements against the current frame are queued before RIFE and SPAN of the current pair: at its
// turn, scores_take only waits for them.
//
// RIFE input: the frames of the pair once, on the measurement lane and in the other of the two inputs, then
// the instant alone for the other instants.
#include <memory>
#include <utility>

#include "chain/run/pair_marks.h"
#include "chain/run/upscale_stage.h"
#include "core/log.h"
#include "core/trace.h"
#include "kernels/spec/detect.h"

namespace kirari::app::play {

// --- Measurements ahead ---

std::expected<void, Refusal> UpscaleStage::allocate_ahead() {
  gpu::Backend& backend = *setup_.backend;
  const auto alloc = [&](std::unique_ptr<gpu::TensorBuffer>& into, int width,
                         int height) -> std::expected<void, Refusal> {
    auto tensor = backend.alloc_tensor(gpu::TensorType::F16, gpu::Shape{.dims = {1, 3, height, width}});
    if (!tensor) return std::unexpected(std::move(tensor.error()));
    into = std::move(*tensor);
    return {};
  };
  if (auto ok = alloc(ahead_.rgb, setup_.work_width, setup_.work_height); !ok) return ok;
  if (frames_.now().reduced) {
    if (auto ok = alloc(ahead_.at_rife, setup_.rife_width, setup_.rife_height); !ok) return ok;
  }
  // Shot by shot: the stage starts under RIFE (drba() false), DistilDRBA's buffers are added here.
  if (setup_.drba_by_shot) {
    if (auto ok = allocate_drba(); !ok) return ok;
  }
  return smooth_possible() ? allocate_smooth() : std::expected<void, Refusal>{};
}

bool UpscaleStage::take_ahead(const DecodedFrame& frame, const gpu::IngestSpec& spec) {
  const bool ready = ahead_.id == frame.id && ahead_.epoch == frame.epoch && ahead_.reduce == spec.reduce;
  ahead_.id.reset();
  adopt_gmfss_ahead(frame, ready);
  if (!ready) {
    ahead_.ticket = 0;
    return false;
  }
  // The current buffer (the frame before the previous one) will receive the next one.
  std::swap(frames_.now().rgb, ahead_.rgb);
  frames_.debanded = ahead_.debanded;
  if (ahead_.at_rife) std::swap(frames_.now().reduced, ahead_.at_rife);
  return true;
}

std::expected<bool, Refusal> UpscaleStage::ingest_plain(const DecodedFrame& frame, gpu::IngestSpec spec,
                                                        const gpu::Tensor& rgb) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  spec.deband = wants_deband() && ops.debands_on_ingest();
  if (auto ok = ops.ingest(frame, spec, rgb); !ok) return std::unexpected(std::move(ok.error()));
  return spec.deband ? std::expected<bool, Refusal>{true} : deband_source(rgb);
}

std::expected<bool, Refusal> UpscaleStage::deband_source(const gpu::Tensor& rgb) {
  if (!wants_deband()) return false;
  auto ok = setup_.backend->kernels()->deband(rgb);
  if (ok) return true;
  if (ok.error().code != RefusalCode::FormatUnsupported) return std::unexpected(std::move(ok.error()));
  deband_op_ = false;  // the display debands instead
  return false;
}

std::expected<gpu::PairScores, Refusal> UpscaleStage::pair_scores() {
  KIRARI_TRACE("rife.scores");
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (auto taken = std::exchange(ahead_taken_, std::nullopt);
      taken && frames_.previous && taken->first == frames_.previous->id)
    return taken->second;  // Smooth: read back ahead
  const std::uint64_t ticket = std::exchange(ahead_.ticket, 0);
  if (ticket != 0 && frames_.previous && ahead_.left == frames_.previous->id) {
    if (auto taken = ops.scores_take(ticket)) return taken;
  }
  return ops.scores_now(decision_source(frames_.before().at_rife()),
                        decision_source(frames_.now().at_rife()));
}

bool UpscaleStage::next_pair_measured() const {
  if (setup_.live == nullptr) return true;
  if (setup_.live->quiet()) return false;  // hidden, or the interface first: plan_grid interpolates nothing
  if (setup_.live->free_active()) return true;
  const Factor factor = setup_.live->factor_now();
  return factor.num > factor.den;
}

bool UpscaleStage::motion_direct(float t) const {
  if (!by_motion() || !flow_max_async_ || (setup_.live && setup_.live->keep_poses())) return false;
  return (strong_motion_ && intermediates_ > 1) || (intermediates_ == 1 && t != 0.5F);
}

std::expected<void, Refusal> UpscaleStage::look_ahead(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                                      bool always_scores) {
  const DecodedFrame* after = next();
  if (after == nullptr || after->width != setup_.source_width || after->height != setup_.source_height)
    return {};
  // Already ingested ahead earlier in this pair (Smooth): nothing to redo.
  if (ahead_.id == after->id && ahead_.epoch == after->epoch && ahead_.reduce == spec.reduce) return {};
  gpu::KernelOps& ops = *setup_.backend->kernels();
  auto debanded = ingest_source(*after, spec, ahead_.rgb->tensor());
  if (!debanded) return std::unexpected(std::move(debanded.error()));
  ahead_.debanded = *debanded;
  if (ahead_.at_rife) {
    if (auto ok = ops.ingest(*after, gpu::IngestSpec{}, ahead_.at_rife->tensor()); !ok) return ok;
  }
  ahead_.id = after->id;
  ahead_.epoch = after->epoch;
  ahead_.reduce = spec.reduce;
  ahead_.ticket = 0;
  if (!ahead_scores_ || !(always_scores || reuse_.measures_pairs() || next_pair_measured())) return {};
  const gpu::Tensor& next_source = ahead_.at_rife ? ahead_.at_rife->tensor() : ahead_.rgb->tensor();
  auto ticket = ops.scores_start(decision_source(frames_.now().at_rife()), decision_source(next_source));
  if (!ticket) {
    if (ticket.error().code != RefusalCode::FormatUnsupported)
      return std::unexpected(std::move(ticket.error()));
    ahead_scores_ = false;  // the ingestion ahead still serves
    return {};
  }
  ahead_.ticket = *ticket;
  ahead_.left = frame.id;
  return {};
}

// --- RIFE input ---

std::expected<void, Refusal> UpscaleStage::prepare_rife_input() {
  // The first instant RIFE will estimate: the middle for the motion variant, unless the strong motion of the
  // previous pair makes it skip (direct_run_, decided at the first instant; rife_time corrects a wrong
  // forecast).
  const bool direct = motion_direct(instants_[0].t);
  const float t = by_motion() && !direct ? 0.5F : instants_[0].t;
  rife_pair_ = (rife_pair_ + 1) % copies_;
  return write_rife_pair(t);
}

std::expected<void, Refusal> UpscaleStage::write_rife_pair(float t) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const gpu::Tensor& a = frames_.before().at_rife();
  const gpu::Tensor& b = smooth_first_ ? smooth_b_rife() : frames_.now().at_rife();
  std::expected<void, Refusal> ok;
  bool written = false;
  if (rife_mesh_[rife_pair_] && rife_pair_op_) {
    ok = ops.rife_pair(a, b, t, rife_in());
    written = ok || ok.error().code != RefusalCode::FormatUnsupported;
    if (!written) rife_pair_op_ = false;
  }
  if (!written) {
    ok = ops.rife_input(a, b, t, rife_in());
    rife_mesh_[rife_pair_] = ok.has_value();
  }
  // Smoothed B is not the current source: its encoding will not serve as A for the next pair.
  rife_in_images_[rife_pair_] = {ok ? frames_.serial_before() : 0U,
                                 ok && !smooth_first_ ? frames_.serial_now() : 0U};
  rife_in_pair_ = ok.has_value();
  rife_in_t_ = t;
  return ok;
}

std::expected<void, Refusal> UpscaleStage::fill_rife_input(float t) {
  KIRARI_TRACE("rife.pair");
  if (rife_in_pair_ && rife_in_t_ == t) return {};
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (rife_in_pair_ && rife_time_) {
    auto ok = ops.rife_time(rife_in(), t);
    if (ok) rife_in_t_ = t;
    if (ok || ok.error().code != RefusalCode::FormatUnsupported) return ok;
    rife_time_ = false;
  }
  return write_rife_pair(t);
}

// --- Cuts, counters and pair debugging ---

namespace {
constexpr std::uint64_t kDisagreementsLogged = 100;  // disagreements written to the log, the first ones
}  // namespace

// The pre-analysis shots decide when they cover the pair; RIFE only reports, and only wins over "same shot"
// with an isolated cut (CutBurst, rife_plan.h).
void UpscaleStage::judge_cuts(const DecodedFrame& frame, PairFacts& facts) {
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

void UpscaleStage::count_measured(const PairFacts& facts) {
  const bool cut = pair_cut(facts);
  if (cut) forget_motion();
  // The counters only move for a pair that interpolates: at ×1 (SPAN alone, tiles), cuts and held drawings
  // without pairs gave the statistics ratios over nothing.
  if (facts.factor <= 1) return;
  ++pairs_;
  if (setup_.live) setup_.live->count_pair();
  if (cut) {
    ++cuts_;
    if (setup_.live) setup_.live->count_cut();
  } else if (facts.scores && kernels::is_held(facts.scores->worst_block)) {
    ++held_;
    if (setup_.live) setup_.live->count_held();
  }
}

// A Fast mode pair: its frames enter the rate (FreeRate) and the count of "Turn off interpolation if the card
// cannot keep up" (motion_cut.h): a moving pair owes at least one interpolated frame. A cut or a held drawing
// owes none; a pair reduced to its source because RIFE is late (the Fast mode spacing, or N = 1 at constant
// step) owes one without carrying it.
void UpscaleStage::count_free(const PairFacts& facts, int written, bool source_only) {
  if (written > 0) setup_.live->free_produced(written, host_now_us());
  if (intermediates_ > 0) {
    setup_.live->count_owed(intermediates_);
    return;
  }
  const bool by_design = facts.scores && (pair_cut(facts) || kernels::is_held(facts.scores->worst_block));
  if (source_only && !by_design) setup_.live->count_owed(0);
}

void UpscaleStage::mark_pair(const DecodedFrame& frame, const PairFacts& facts) {
  if (setup_.live == nullptr || !setup_.live->pair_marks_on() || !facts.scores || !frames_.previous) return;
  const bool cut = pair_cut(facts);
  if (!cut && !kernels::is_held(facts.scores->worst_block)) return;  // a moving pair: nothing to show
  if (frames_.previous->pts_us == kNoPts || frame.pts_us == kNoPts) return;
  const PairMark mark{.epoch = frame.epoch,
                      .from_us = frames_.previous->pts_us,
                      .to_us = frame.pts_us,
                      .verdict = cut ? PairVerdict::Cut : PairVerdict::Held};
  setup_.live->pair_marks().add(mark);
  log_channel("gpu")->info("{}", pair_mark_line(mark, *facts.scores, facts.known_cut, useful_area_));
}

}  // namespace kirari::app::play
