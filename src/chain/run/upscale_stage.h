// The gpu stage of the vertical slice on a loaded backend (gpu/backend.h). Each decoded frame is ingested as
// RGB FP16 at the working size (downscaled by the menu's filter, LiveSettings::reduction, if it is smaller
// than the source). With an interpolation engine, the pair (previous frame, frame) gives the instants of its
// output grid (upscale_grid.h), the frame itself when it is on the grid; rife_plan.h decides whether the
// engine runs. Each output is upscaled by SPAN (×2) and written into a ring slot that render presents.
// Without a SPAN engine, the output passes through at the working size.
//
// UpscaleStage only orchestrates: what is done for each arriving frame and for each output, in which order
// and on which lane. Each part of the chain is an object that owns its tensors, its state and its counters:
// the ingestion with TemporalFix (upscale_temporal.h), the frame analysis (upscale_analysis.h), the verdict
// of the pairs (upscale_pairs.h), the next frame ahead (upscale_ahead.h), Smooth (upscale_smooth.h), SPAN
// (upscale_span.h), the output grid (upscale_grid.h), RIFE (upscale_rife.h, upscale_motion.h), DistilDRBA
// (upscale_drba.h), GMFSS (upscale_gmfss.h) and the slot writes (slot_writer.h). What they share is in
// upscale_shared.h.
//
// Chain order: the interpolation engine estimates motion at the working size, or smaller. The warp and the
// blend are done before SPAN (SPAN then cleans up their small defects), or after it (warp_after_span: one
// SPAN per source instead of one per created frame); the Auto order puts the warp after SPAN above a
// 1080-line output or from ×3 (settings.h, warp_after_span).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>

#include "chain/run/host_waits.h"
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
#include "core/frame.h"
#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

class UpscaleStage final : public RingStage {
 public:
  // Refusal: backend without kernels, slots missing or of a size that is not the engine's output
  // (ShapeInvalid), RIFE factor out of range, tensors refused by the backend, thread refused.
  static std::expected<std::unique_ptr<VideoStage>, Refusal> start(VideoStageInit init, UpscaleSetup setup);
  ~UpscaleStage() override;

 private:
  UpscaleStage(VideoStageInit init, UpscaleSetup setup);
  std::expected<void, Refusal> allocate();
  // The intermediate frames (middles_), factor times the working size.
  std::expected<void, Refusal> allocate_middles(int factor);
  std::size_t frames_ahead() const override { return frames_ahead_; }
  std::expected<void, Refusal> health() override { return setup_.backend->kernels()->health(); }

  // --- The arriving frame ---

  std::expected<std::uint32_t, Refusal> outputs(const DecodedFrame& frame) override;
  std::expected<void, Refusal> ingest_arrival(const DecodedFrame& frame, const gpu::IngestSpec& spec);
  // Per-shot Auto changes the engine: what the one being left had launched ahead for the arriving frame is
  // read back and forgotten; the frame is ingested again.
  std::expected<void, Refusal> leave_engine();
  bool fits(const DecodedFrame& frame) const;  // of the size the chain was built for
  std::expected<OutputGrid::Step, Refusal> plan_grid(const DecodedFrame& frame);
  // The pair measured, if something uses it; returns the host wait (µs).
  std::expected<std::int64_t, Refusal> measure_pair(const DecodedFrame& frame, PairFacts& facts,
                                                    bool free_mode);
  std::expected<void, Refusal> settle_span(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                           const PairFacts& facts);
  void record_pair_flags(const DecodedFrame& frame, const PairFacts& facts, bool free_mode, bool runs,
                         std::int64_t lead_us);
  // The work queued before the first output: the engine's input, b's SPAN, the next frame, then the passes
  // that do not need a slot.
  std::expected<void, Refusal> finish_pair_setup(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                                 const PairFacts& facts);
  std::expected<void, Refusal> run_early();
  bool passed(const DecodedFrame& frame, const DecodedFrame& next) override;

  // --- Its outputs ---

  std::int64_t planned_gap_us(std::uint32_t output) const override { return plan_.at(output).gap_us; }
  std::int64_t spacing_us() const override { return plan_.spacing_us; }
  Fate fate(const DecodedFrame& frame, std::uint32_t output) override;
  Fate drba_fate(std::uint32_t output);
  // The output repeats a source already on screen: left there, or written again for its AV1 grain to move.
  enum class Again : std::uint8_t { No, Before, Source };
  Fate on_screen(Again source);
  Fate writes_b(std::uint32_t output);  // an output of the side of b: the one that writes it, or b again
  // The instant is past, and leaving it costs the screen nothing (Fate::Late).
  bool left_late(const DecodedFrame& frame, std::uint32_t output) const;
  void skip(const DecodedFrame& frame, std::uint32_t output) override;
  std::expected<void, Refusal> late(const DecodedFrame& frame, std::uint32_t output) override;
  std::expected<Output, Refusal> produce(const DecodedFrame& frame, std::uint32_t output, std::uint32_t slot,
                                         std::uint64_t wait_value, std::uint64_t signal_value) override;
  std::expected<Output, Refusal> produce_source(const DecodedFrame& frame, std::int64_t pts_us,
                                                std::uint32_t slot, const gpu::RingWrite& sync);
  // The source before the pair, which nothing showed (OutputPlan::Instant::left).
  std::expected<Output, Refusal> produce_before(std::int64_t pts_us, std::uint32_t slot,
                                                const gpu::RingWrite& sync);
  // The source of again_, from SPAN's kept output.
  std::expected<Output, Refusal> produce_again(const DecodedFrame& frame, const OutputPlan::Instant& instant,
                                               std::uint32_t slot, const gpu::RingWrite& sync);
  // The intermediate frame of output `output` of the plan, into out.
  std::expected<void, Refusal> interpolate(std::uint32_t output, const Target& out);

  StageShared shared_;
  const UpscaleSetup& setup_ = shared_.setup;
  StageLane& lane_ = shared_.lane;
  SourceFrames& frames_ = shared_.frames;
  ShotEngines& engines_ = shared_.engines;

  // The objects of the chain; each one only knows those above it.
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
  DrbaStage drba_{shared_, temporal_, pairs_, span_, plan_, scores_waits_};
  GmfssStage gmfss_{shared_, ahead_, smooth_, grid_};

  // Fixed for the stage's life: main reads it too, through idle().
  std::size_t frames_ahead_ = 0;
  // The epoch of the last source the stage decided (outputs). A source skipped for lateness (passed) clears
  // the previous frame without starting an epoch: the measurements of Auto and Fast mode go on.
  std::optional<std::uint32_t> seen_epoch_;
  std::uint64_t skipped_ = 0;  // source frames skipped before computation (passed)

  // Intermediate frame, one per instant in turn: 1 × 3 × h × w, or at the output size when the warp follows
  // SPAN; none when the warp writes the slot. copies_, like RIFE's input: two when the backend has several
  // lanes, one is written while the other is still read; one otherwise.
  std::uint32_t copies_ = 1;
  std::array<std::unique_ptr<gpu::TensorBuffer>, 2> middles_;
  std::uint32_t middle_at_ = 0;
  std::uint32_t middles_done_ = 0;  // those of the pair, the one in production included

  // The fate of the pair's outputs (upscale_fate.cpp).
  bool uninterpolated_ = false;  // the pair is deliberately left without interpolation
  bool copy_pair_ = false;       // after a held drawing: no pass, only b is written
  bool copy_written_ = false;    // it is written
  bool b_shown_ = false;         // DistilDRBA: b is written in this pair (held b side)
  // The output that writes b (b_shown_, copy_written_): fate() is asked again when the output waits for a
  // slot, and must then return Write again, not Same.
  std::uint32_t b_output_ = 0;
  bool held_same_ = false;  // source of a held drawing, already on screen: Same
  // The display puts AV1 grain back on this pair: an image already on screen is written again at each
  // instant, as the export does, or its grain would freeze with it. Only in playback
  // (UpscaleSetup::skip_held).
  bool grain_moves_ = false;
  bool moves_grain(const DecodedFrame& frame) const;
  Again again_ = Again::No;  // what the output fate() judged last repeats; produce follows it
  // The source on screen: the last frame written, or a source left because it repeats it; none after an
  // interpolated frame. A source dropped for being late never gets here.
  std::optional<SourceId> shown_;
  // The left source of the pair is on screen.
  bool before_shown() const { return shown_ && frames_.previous && *shown_ == frames_.previous->id; }
  // Fate::Late (UpscaleSetup::late_fate): true for the current pair; the instants left, and those computed
  // anyway after their instant (target: 0).
  bool late_fate_now_ = false;
  std::uint64_t late_dropped_ = 0;
  std::uint64_t late_computed_ = 0;
};

}  // namespace kirari::app::play
