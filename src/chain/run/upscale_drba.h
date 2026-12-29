// DistilDRBA in the gpu stage (upscale_stage.h, kernels/spec/distil_drba.h): four working frames, the frame
// before the pair, a and b (SourceFrames), and the one after, ingested as soon as it arrives behind b and
// measured against b; its measurements are reused when it becomes b. The buffers rotate without copying: the
// old frame before receives the next one.
//
// An intermediate frame: two rife_input in 7 planes, (img0, img1) and (img1, img2) at instant u of drba_call,
// one graph pass, then rife_crop (image variant) or the warp of a and b (motion variant). Without the frame
// on one side (start of epoch, cut, end of stream), the missing side repeats the center frame like the head
// and the end of infer.py. A held side (identical drawing) returns the frame of that side without a network
// pass.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>

#include "chain/run/host_waits.h"
#include "chain/run/kept_encodings.h"
#include "chain/run/upscale_grid.h"
#include "chain/run/upscale_pairs.h"
#include "chain/run/upscale_shared.h"
#include "chain/run/upscale_span.h"
#include "chain/run/upscale_temporal.h"
#include "chain/run/upscale_warp.h"
#include "core/frame.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"
#include "kernels/spec/distil_drba.h"

namespace kirari::app::play {

class DrbaStage {
 public:
  // waits: where the readbacks of the pair measurements are timed.
  DrbaStage(StageShared& shared, TemporalIngest& ingest, const PairJudge& pairs, SpanStage& span,
            const OutputPlan& plan, HostWaits& waits)
      : shared_(shared), ingest_(ingest), pairs_(pairs), span_(span), plan_(plan), waits_(waits) {}
  std::expected<void, Refusal> allocate();

  // --- The arriving frame ---

  // frame becomes b, instead of its ingestion, unless it was already ingested behind the previous one: the
  // frame before the pair moves into before_.
  std::expected<void, Refusal> arrive(const DecodedFrame& frame, const gpu::IngestSpec& spec);
  // The pair measurements, taken over from the previous arrival if it took them for its next frame.
  std::expected<gpu::PairScores, Refusal> scores(const DecodedFrame& frame);
  struct PairState {
    bool measured = false;     // the next frame is to be measured against b
    bool continuous = false;   // measured and without a cut: a is the frame before the next pair
    bool before_held = false;  // (before, a) is a held drawing
  };
  // The next frame, if it is waiting, ingested behind b.
  std::expected<void, Refusal> next(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                    const PairState& pair);
  // frame is skipped without computation: already ingested, it stays the frame before the pair that follows.
  void skipped(const DecodedFrame& frame);
  // Another engine takes the next frame: what was measured on it is read back and forgotten.
  std::expected<void, Refusal> forget_next();

  // --- Outputs ---

  // Instant t is returned without a pass: the side of the pair it looks at is a held drawing.
  std::expected<bool, Refusal> side_held(float t);
  // The intermediate frame of output `output` of the plan, into out. from: the pair, at the size of out.
  std::expected<void, Refusal> interpolate(std::uint32_t output, const WarpSources& from, const Target& out);
  bool copied() const { return copied_; }  // the last one made is the copy of a held side

  // An instant of a held side the stage wrote without interpolate, for the log.
  void shown_again() { ++held_; }
  void log() const;

 private:
  // An input of the graph, and the numbers of the two frames whose RGB planes it holds (WorkFrame::serial):
  // on the same ones only the instant changes (rife_time), whatever buffers they moved to.
  struct Input {
    std::unique_ptr<gpu::TensorBuffer> planes;  // 1 × 7 × ph × pw
    std::array<std::uint64_t, 2> images{};
    std::uint64_t used = 0;  // the last pass that read it
  };
  // The measurement of (b, after) read back. timed: the host wait goes to the final profile.
  std::expected<void, Refusal> settle(bool timed);
  void keep_scores(const gpu::PairScores& scores);
  // The input of a pass that holds these two frames, otherwise the one unused for longest: never the one that
  // holds other, which the same pass reads.
  Input& input_of(const std::array<std::uint64_t, 2>& wanted, const std::array<std::uint64_t, 2>& other);
  std::expected<void, Refusal> fill(Input& input, const WorkFrame& first, const WorkFrame& second, float u,
                                    bool reads_time);
  std::expected<void, Refusal> run(const kernels::DrbaCall& call, std::span<gpu::Tensor> results);

  StageShared& shared_;
  const UpscaleSetup& setup_ = shared_.setup;
  SourceFrames& frames_ = shared_.frames;
  TemporalIngest& ingest_;
  const PairJudge& pairs_;
  SpanStage& span_;
  const OutputPlan& plan_;
  HostWaits& waits_;

  // Each valid if nothing separates it from the pair (same epoch, no cut).
  WorkFrame before_;
  WorkFrame after_;
  bool before_ok_ = false;
  bool after_ok_ = false;
  bool before_held_ = false;
  bool after_held_ = false;  // (b, after) is a held drawing: the instants after ½ are b
  bool continuous_ = false;  // the current pair follows the previous one without a cut, measurements taken

  // The frame after, ingested ahead; its downscale, changed live, makes it be ingested again.
  std::optional<SourceId> after_id_;
  std::uint32_t after_epoch_ = 0;
  gpu::Reduction after_reduce_;
  bool after_debanded_ = false;
  // Measurement of (b, after) started without waiting (scores_start): read back at the first output that
  // needs it, or at the arrival of after, the GPU having then finished. b_at_, after_at_: the measured pair,
  // the cut being judged as for (a, b), with the pre-analysis shots.
  std::optional<std::uint64_t> after_ticket_;
  std::optional<gpu::PairScores> after_scores_;
  SourceAt b_at_;
  SourceAt after_at_;
  // Frame skipped for being late, already ingested as after: it stays the frame before the pair that follows
  // the resume. bridge_: to measure against the resume frame; bridge_ticket_: this measurement, read back at
  // the arrival of the frame after.
  bool bridge_ = false;
  std::optional<std::uint64_t> bridge_ticket_;
  std::int64_t bridge_left_us_ = kNoPts;  // the instants of the two among the shots (shot_us)
  std::int64_t bridge_right_us_ = kNoPts;

  // The pairs (before, a), (a, b) and (b, after): the outputs before ½ read the first two, the others the
  // last two, which the next source frame finds again. A single pair is thus written per source frame.
  std::array<Input, 3> inputs_;
  bool time_op_ = true;                      // false if the backend refuses rife_time
  bool frames_op_ = true;                    // the same for rife_frames
  KeptEncodings<3> encoded_;                 // by the last pass carried through
  std::unique_ptr<gpu::TensorBuffer> out_;   // image variant: 1 × 3 × ph × pw
  std::unique_ptr<gpu::TensorBuffer> flow_;  // motion variant: 1 × 4 × ph × pw
  std::unique_ptr<gpu::TensorBuffer> mask_;  // 1 × 1 × ph × pw
  bool copied_ = false;
  std::uint64_t runs_ = 0;
  std::uint64_t edges_ = 0;  // passes without the frame on one side (start, cut, end)
  std::uint64_t held_ = 0;   // instants returned without a pass: the side of the pair is a held drawing
};

}  // namespace kirari::app::play
