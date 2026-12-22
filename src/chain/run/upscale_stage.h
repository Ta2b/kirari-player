// The gpu stage of the vertical slice on a loaded backend (gpu/backend.h). Each decoded frame is ingested as
// RGB FP16 at the working size (downscaled by the menu's filter, LiveSettings::reduction, if it is smaller
// than the source). With RIFE, the pair (previous frame, frame) gives the instants of its output grid
// (core/cadence.h: t = k/N for ×N; ×1.5 alternates t = 2/3, then t = 1/3 and the frame), the frame itself
// when it is on the grid (rife_plan.h decides whether RIFE runs). Each output is upscaled by SPAN (×2) and
// written into a ring slot that render presents. Without a SPAN engine, the output passes through at the
// working size.
//
// DistilDRBA (kernels/spec/distil_drba.h) too, at the working size: one pass of its graph per intermediate
// frame, on three frames; it reads the frame after the pair, one frame of latency.
//
// Chain order: RIFE estimates motion at the working size. The warp and the blend are done before SPAN (SPAN
// then cleans up their small defects), or after it (warp_after_span: one SPAN per source instead of one per
// created frame); the Auto order puts the warp after SPAN above a 1080-line output or from ×3 (settings.h,
// warp_after_span).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chain/run/host_waits.h"
#include "chain/run/live_settings.h"
#include "chain/run/rife_plan.h"
#include "chain/run/ring_stage.h"
#include "chain/run/slot_writer.h"
#include "chain/run/upscale_ahead.h"
#include "chain/run/upscale_analysis.h"
#include "chain/run/upscale_drba.h"
#include "chain/run/upscale_gmfss.h"
#include "chain/run/upscale_grid.h"
#include "chain/run/upscale_motion.h"
#include "chain/run/upscale_pairs.h"
#include "chain/run/upscale_rife.h"
#include "chain/run/upscale_setup.h"
#include "chain/run/upscale_shared.h"
#include "chain/run/upscale_smooth.h"
#include "chain/run/upscale_span.h"
#include "chain/run/upscale_temporal.h"
#include "chain/run/upscale_warp.h"
#include "chain/run/video_stage.h"
#include "core/cadence.h"
#include "core/ring.h"
#include "gpu/backend.h"
#include "gpu/kernel_ops.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/frame_stats.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/warp.h"

namespace kirari::app::play {

// --- The stage ---

class UpscaleStage final : public RingStage {
 public:
  // Refusal: backend without kernels, slots missing or of a size that is not the engine's output
  // (ShapeInvalid), RIFE factor out of range, tensors refused by the backend, thread refused.
  static std::expected<std::unique_ptr<VideoStage>, Refusal> start(VideoStageInit init, UpscaleSetup setup);
  ~UpscaleStage() override;

 private:
  UpscaleStage(VideoStageInit init, UpscaleSetup setup);
  std::expected<void, Refusal> allocate();
  std::expected<std::uint32_t, Refusal> outputs(const DecodedFrame& frame) override;
  std::expected<void, Refusal> ingest_arrival(const DecodedFrame& frame, const gpu::IngestSpec& spec);
  std::expected<std::int64_t, Refusal> measure_pair(const DecodedFrame& frame, PairFacts& facts);
  std::expected<void, Refusal> settle_span(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                           const PairFacts& facts);
  void record_pair_flags(const DecodedFrame& frame, const PairFacts& facts, bool free_mode, bool runs,
                         std::int64_t lead_us);
  std::expected<std::uint32_t, Refusal> finish_pair_setup(const DecodedFrame& frame,
                                                          const gpu::IngestSpec& spec, const PairFacts& facts,
                                                          bool free_mode, bool runs, std::int64_t lead_us);
  std::expected<void, Refusal> health() override { return setup_.backend->kernels()->health(); }
  bool passed(const DecodedFrame& frame, const DecodedFrame& next) override;
  Fate fate(const DecodedFrame& frame, std::uint32_t output) override;
  std::int64_t planned_gap_us(std::uint32_t output) const override { return plan_.at(output).gap_us; }
  void skip(const DecodedFrame& frame, std::uint32_t output) override;
  std::expected<void, Refusal> late(const DecodedFrame& frame, std::uint32_t output) override;
  Fate drba_fate(std::uint32_t output);
  // DistilDRBA, instant written for held b: the source frame itself (left == right), on screen afterwards.
  Output held_b(Output made, const DecodedFrame& frame, std::uint32_t output);
  std::expected<Output, Refusal> produce(const DecodedFrame& frame, std::uint32_t output, std::uint32_t slot,
                                         std::uint64_t wait_value, std::uint64_t signal_value) override;
  std::expected<Output, Refusal> produce_source(const DecodedFrame& frame, std::int64_t pts_us,
                                                std::uint32_t slot, const gpu::RingWrite& sync);
  std::expected<Output, Refusal> produce_spanned_middle(const DecodedFrame& frame, std::uint32_t output,
                                                        std::uint32_t slot, const gpu::RingWrite& sync,
                                                        Output made);
  std::expected<Output, Refusal> produce_direct_middle(const DecodedFrame& frame, std::uint32_t output,
                                                       std::uint32_t slot, const gpu::RingWrite& sync,
                                                       Output made);
  std::expected<void, Refusal> interpolate_unspanned(std::uint32_t output, float t);
  bool interpolates() const { return engines_.interpolates(); }
  bool drba() const { return engines_.drba(); }
  bool drba_motion() const { return engines_.drba_motion(); }
  // DistilDRBA (upscale_drba.cpp): its tensors; the arrival of frame b instead of its ingestion
  // (the current working frame receives b, the frame before the pair moves into drba_.before); the pair
  // measurements (taken over from the previous arrival if it took them for its next frame); the next frame
  // ingested into drba_.after and measured against b; then the intermediate frame output + 1 of outputs_ into
  // middle().
  std::expected<void, Refusal> allocate_drba();
  std::expected<void, Refusal> drba_arrive(const DecodedFrame& frame, const gpu::IngestSpec& spec);
  // The skipped frame, kept as the frame before.
  void keep_skipped(const DecodedFrame& frame);
  kernels::RifeGeometry drba_geometry() const;  // where DistilDRBA estimates: RIFE's size
  std::expected<gpu::PairScores, Refusal> drba_scores(const DecodedFrame& frame);
  std::expected<void, Refusal> drba_next(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                         bool measure);
  // Before the next frame: b's SPAN ahead, then drba_next under DistilDRBA.
  std::expected<void, Refusal> before_next(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                           const PairFacts& facts);
  // timed: the host wait of the readback goes to the final profile (keep_scores_wait).
  std::expected<void, Refusal> settle_after_scores(bool timed = true);
  void keep_scores_wait(std::int64_t waited_us);
  std::expected<void, Refusal> interpolate_drba(std::uint32_t output);
  // Motion variant: the pass returns flow and mask, then the warp of a and b (upscaled if spanned, working
  // otherwise) into out.
  std::expected<void, Refusal> interpolate_drba_motion(std::uint32_t output, const Target& out);
  // The pass inputs for this call (rife_input, or rife_time when the frames are already there), then the
  // pass.
  std::expected<void, Refusal> run_drba(const kernels::DrbaCall& call, std::span<gpu::Tensor> results);
  // The instant is returned without a pass: the side of the pair it looks at is a held drawing.
  bool drba_side_held(const kernels::DrbaCall& call) const;
  bool by_motion() const { return engines_.by_motion(); }
  const gpu::Tensor& decision_source(const gpu::Tensor& t) const { return temporal_.decision_source(t); }
  bool warps_spanned() const { return engines_.warps_spanned(); }
  bool copy_pair_ = false;  // RIFE with poses after a held drawing: no pass, only b is written
  bool b_shown_ = false;    // DistilDRBA: b is written in this pair (held b side)
  // The output that writes b (b_shown_, copy_written_): fate() is asked again when the output waits for a
  // slot, and must then return Write again, not Same.
  std::uint32_t b_output_ = 0;
  bool held_same_ = false;     // source of a held drawing, already on screen: Same
  bool shown_source_ = false;  // the last frame written is a source
  bool copy_written_ = false;  // b is written in this pair
  StageShared shared_;
  const UpscaleSetup& setup_ = shared_.setup;
  StageLane& lane_ = shared_.lane;
  SourceFrames& frames_ = shared_.frames;
  ShotEngines& engines_ = shared_.engines;
  SlotWriter writer_{setup_};
  TemporalIngest temporal_{shared_};
  SourceAnalysis analysis_{setup_};
  PairJudge pairs_{setup_, frames_, analysis_};
  LookAhead ahead_{shared_, temporal_};
  SmoothHold smooth_{shared_, temporal_, ahead_, pairs_};
  HostWaits scores_waits_;  // readback of the pair measurements (scores_now, scores_take)
  SpanStage span_{shared_, writer_, temporal_, smooth_, scores_waits_};
  OutputGrid grid_{shared_, smooth_};
  const OutputPlan& plan_ = grid_.outputs();
  RifePasses passes_{shared_, smooth_};
  RifeMotion motion_{shared_, passes_, span_, plan_};
  // The epoch of the last source the stage decided (outputs). A source skipped for lateness (passed) clears
  // the previous frame without starting an epoch: the measurements of Auto and Fast mode go on.
  std::optional<std::uint32_t> seen_epoch_;
  // Fixed for the stage's life: main reads it too, through idle().
  std::size_t frames_ahead_ = 0;
  bool uninterpolated_ = false;  // the current pair, deliberately left without interpolation
  void log_interpolation() const;
  // Per-shot Auto changes the engine: what the one being left had launched ahead for the arriving frame is
  // read back and forgotten; the frame is ingested again.
  std::expected<void, Refusal> leave_engine();
  // Buffers passed from one lane to another (RIFE input, intermediate frame): two when the backend has
  // several lanes, one is written while the other is still read; one otherwise.
  std::uint32_t copies_ = 1;
  std::unique_ptr<gpu::TensorBuffer> rife_out_;  // DistilDRBA's image: 1 × 3 × ph × pw
  // 1 × 3 × h × w: cropped intermediate frame, one per instant in turn (next_middle).
  std::array<std::unique_ptr<gpu::TensorBuffer>, 2> middles_;
  std::uint32_t middle_at_ = 0;
  const gpu::Tensor& middle() const { return middles_[middle_at_]->tensor(); }
  void next_middle() { middle_at_ = (middle_at_ + 1) % copies_; }
  // GMFSS (upscale_gmfss.cpp): its tensors, one fusion at each instant into middle().
  GmfssBuffers gmfss_;
  bool gmfss_only() const { return engines_.gmfss_only(); }
  std::expected<void, Refusal> allocate_gmfss();
  std::expected<void, Refusal> run_gmfss(float t, const gpu::Tensor& into);
  std::expected<void, Refusal> fuse_gmfss(float t,
                                          const gpu::Tensor& padded);  // the fusion, without cropping
  std::expected<void, Refusal> run_gmfss_pair();   // the "pair" graph, on its lane, in the other set
  std::expected<void, Refusal> run_gmfss_early();  // at arrival: the fusions
  std::expected<void, Refusal> run_gmfss_ahead();  // the next pair ahead, in the other set
  bool gmfss_ahead_expired() const;
  void adopt_gmfss_ahead(const DecodedFrame& frame, bool taken);  // at the arrival of the frame after
  // At the end of outputs(): the pair decided and its passes queued, when it allows it.
  std::expected<void, Refusal> run_early();
  DrbaBuffers drba_;
  std::uint64_t skipped_ = 0;  // source frames skipped before computation (passed)
  // Fate::Late (UpscaleSetup::late_fate): true for the current pair; the instants left, and those computed
  // anyway after their instant (target: 0).
  bool late_fate_now_ = false;
  std::uint64_t late_dropped_ = 0;
  std::uint64_t late_computed_ = 0;
  std::uint32_t middles_done_ = 0;  // the pair's intermediate frames, the one in production included
  std::size_t frames_ahead() const override { return frames_ahead_; }
  // The output of a source frame shown as is.
  Output source_output(std::int64_t pts_us, SourceId id) const;
  // Intermediate frame at the output size, when the warp follows SPAN (one per instant in turn, like
  // middles_).
  std::array<std::unique_ptr<gpu::TensorBuffer>, 2> middle_outs_;
  const gpu::Tensor& middle_out() const { return middle_outs_[middle_at_]->tensor(); }
  bool drba_held_ = false;  // the instant in production copies a held side (Output::repeated)
};

}  // namespace kirari::app::play
