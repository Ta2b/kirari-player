// SPAN in the gpu stage (upscale_stage.h): the upscaled frames, their moving tiles and their reuse on a held
// drawing (upscale_reuse.h), and the grade before the warp, done in place on SPAN's output.
//
// Two shapes. Warp after SPAN (ShotEngines::warps_spanned), or without SPAN the graded copies: each source
// has its upscaled buffer, which the warps read. Otherwise SPAN runs on each output, source or created frame,
// into a single buffer.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>

#include "chain/run/host_waits.h"
#include "chain/run/rife_plan.h"
#include "chain/run/slot_writer.h"
#include "chain/run/source_grade.h"
#include "chain/run/upscale_reuse.h"
#include "chain/run/upscale_shared.h"
#include "chain/run/upscale_smooth.h"
#include "chain/run/upscale_temporal.h"
#include "chain/run/upscale_warp.h"
#include "core/frame.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

class SpanStage {
 public:
  // waits: where the readback of the measurement against the anchor is timed. Takes the setup's grader.
  SpanStage(StageShared& shared, const SlotWriter& writer, const TemporalIngest& ingest,
            const SmoothHold& smooth, HostWaits& waits);
  std::expected<void, Refusal> allocate();

  // --- The arriving frame ---

  // Every pair is measured, at N = 1 too: SPAN alone and the tiles.
  bool measures_pairs() const { return reuse_.measures_pairs(); }
  struct PairState {
    bool held = false;  // the pair is a held drawing
    gpu::Reduction reduce;
    std::uint32_t intermediates = 0;
    bool shown_source = false;  // the previous source is on screen, and this one would be left as it is
  };
  // Does the frame take over the anchor's SPAN (held drawing, or copy of a blended hold)? True if it does.
  // Its buffer is chosen here.
  std::expected<bool, Refusal> settle(const DecodedFrame& frame, const PairFacts& facts,
                                      const PairState& pair);
  bool reused() const { return reused_; }
  // In playback (UpscaleSetup::span_early), SPAN of the frame before its first use; b_written: an output of
  // the pair needs it. The grade stays at that first use, its input leaves with SPAN (feed).
  std::expected<void, Refusal> early(bool b_written);
  // The hold of Smooth stopped: b redoes its SPAN.
  void forget_ahead() { ahead_.reset(); }

  // --- What the warps read (warps_spanned) ---

  // SPAN of the current frame into its buffer, once (no pass on a held drawing: the previous frame's);
  // nothing on another chain.
  std::expected<void, Refusal> current();
  // SPAN of the b of a blended hold into the free buffer, once per hold; nothing outside a leading
  // pair, nor on another chain.
  std::expected<void, Refusal> smooth_right();
  WarpSources sources() const {
    return {.a = spanned(frames_.current() ^ 1U), .b = spanned_[right_buf()]->tensor()};
  }
  // sources() ready for a warp: current(), then both graded for the same output, or neither. When the grade
  // changed between them (setting, HDR/SDR output, refusal), a is redone as b is: the screen would grade
  // again the half of the blend that already was, or read SDR codes and PQ codes as one.
  std::expected<void, Refusal> pair();

  // --- Outputs ---

  // The current frame, or a frame created at the working size (warps_spanned: at the output size), into the
  // slot.
  std::expected<void, Refusal> write_source(std::uint32_t slot, const gpu::RingWrite& sync);
  // The source before the current frame, as is, into the slot.
  std::expected<void, Refusal> write_before(std::uint32_t slot, const gpu::RingWrite& sync);
  std::expected<void, Refusal> write_created(const gpu::Tensor& rgb, std::uint32_t slot,
                                             const gpu::RingWrite& sync);
  // The upscaled output of the source before the current frame is there: write_before only copies it.
  bool before_ready() const {
    return setup_.engine == nullptr || engines_.warps_spanned() || (output_has_source_ && !source_written_);
  }
  // The source is not written: the upscaled output is no longer the previous frame's.
  void source_dropped() { output_has_source_ = output_has_source_ && source_written_; }
  // The grade's output (RingFrame::graded) of the current source, and of an intermediate frame, whose two
  // sources are graded alike (pair).
  std::uint32_t source_graded() const;
  std::uint32_t before_graded() const;  // the same for the source before it
  std::uint32_t pair_graded() const;
  // An output is about to be submitted: the head start of the SPAN queued at arrival ends here.
  void submitting();

  void log() const;
  void log_early() const;

 private:
  bool may_lead() const;
  // Queues SPAN of the current frame; the grade stays at the source's first use. ahead: other work of the
  // pair follows before that use.
  std::expected<void, Refusal> body(bool ahead);
  // SPAN of the current frame into the grade's input (SourceGrader::feed); false: not there.
  std::expected<bool, Refusal> feed(std::span<const gpu::Tensor> inputs, std::span<gpu::Tensor> results);
  std::expected<bool, Refusal> reuses(const DecodedFrame& frame, const PairFacts& facts,
                                      const PairState& pair);
  // A working frame into the buf buffer, through SPAN, or copied without it.
  std::expected<void, Refusal> upscale(const gpu::Tensor& rgb, std::uint32_t buf);
  // The grade before the warp of the buf buffer, right after its SPAN: graded_ records it. A refusal of the
  // grade stops it for the playback (the display takes over), without stopping the video.
  std::expected<void, Refusal> grade(std::uint32_t buf, const SourceAt& source, bool debanded);
  // The buf buffer was graded in place with settings that changed since: a held drawing redoes its SPAN.
  bool graded_otherwise(std::uint32_t buf) const;
  // SPAN (if present) then the write into the slot.
  std::expected<void, Refusal> finish(const gpu::Tensor& rgb, bool source, std::uint32_t slot,
                                      const gpu::RingWrite& sync);
  const gpu::Tensor& spanned(std::uint32_t index) const { return spanned_[span_of_[index]]->tensor(); }
  // The buffer of the pair's b.
  std::uint32_t right_buf() const { return smooth_.leading() ? ahead_buf_ : span_of_[frames_.current()]; }

  StageShared& shared_;
  const UpscaleSetup& setup_ = shared_.setup;
  const ShotEngines& engines_ = shared_.engines;
  StageLane& lane_ = shared_.lane;
  const SourceFrames& frames_ = shared_.frames;
  const SlotWriter& writer_;
  const TemporalIngest& ingest_;
  const SmoothHold& smooth_;
  HostWaits& waits_;
  std::shared_ptr<SourceGrader> grader_;

  SpanReuse reuse_;
  bool reused_ = false;  // the current frame takes over the anchor's output
  std::array<std::unique_ptr<gpu::TensorBuffer>, 2> spanned_;  // 1 × 3 × 2h × 2w, or the graded copies
  std::array<std::uint32_t, 2> span_of_{0, 1};                 // the spanned_ buffer of each working frame
  std::array<std::uint32_t, 2> graded_{};                      // of each spanned_ buffer; 0: not graded
  std::array<std::uint64_t, 2> graded_at_{};                   // and SourceGrader::revision at that grade
  struct Upscaled {
    SourceAt at;
    bool debanded = false;
  };
  std::array<Upscaled, 2> upscaled_{};  // the source of each spanned_ buffer, as the grade was asked for it
  std::unique_ptr<gpu::TensorBuffer> output_;  // 1 × 3 × 2h × 2w, without spanned_
  bool output_has_source_ = false;             // it holds the previous frame's SPAN
  bool source_written_ = false;                // or already the current frame's
  bool done_ = false;                          // SPAN of the current frame (current)
  std::optional<SourceId> ahead_;  // SPAN of this frame already done (smooth_right), in ahead_buf_
  std::uint32_t ahead_buf_ = 0;
  bool body_queued_ = false;
  bool fed_ = false;  // it only wrote the grade's input
  std::int64_t body_enqueued_us_ = 0;
  std::uint64_t bodies_ahead_ = 0;
  std::uint64_t bodies_seen_ = 0;
  std::int64_t body_headroom_us_ = 0;
};

}  // namespace kirari::app::play
