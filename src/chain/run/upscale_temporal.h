// The ingestion of the frames the gpu stage works on (upscale_stage.h): the source into a working frame, its
// deband, and temporal stabilization (temporal_fix.h, temporal_window.h).
//
// Stabilized, each frame goes through TemporalFix, which reads seven working frames (three before, the frame,
// three after). The frames enter it raw (ingested and debanded as without it) in buffers kept by pts; the
// model's output takes the place of the ingested frame, so that SPAN, RIFE and the measurements read the
// stabilized frame without knowing anything about it.
//
// Lead: temporal_frames_ahead waits for kTemporalFixRadius more frames behind the furthest one the chain
// reads; at the start of an epoch and at the end of the stream, the window is mirrored
// (TemporalWindow::window).
#pragma once

#include <cstddef>
#include <expected>

#include "chain/run/temporal_window.h"
#include "chain/run/upscale_shared.h"
#include "core/frame.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

// The frames the stage waits for behind the head (RingStage::frames_ahead); base: the chain's without
// stabilization.
std::size_t temporal_frames_ahead(const StageShared& shared, std::size_t base);

class TemporalIngest {
 public:
  explicit TemporalIngest(StageShared& shared) : shared_(shared) {}
  // The window's buffers; frames_ahead: those the stage waits for behind the head.
  std::expected<void, Refusal> allocate(std::size_t frames_ahead);

  // frame into rgb, stabilized if asked, then its deband (fused with the ingestion if the backend can); true
  // if debanded.
  std::expected<bool, Refusal> ingest(const DecodedFrame& frame, gpu::IngestSpec spec,
                                      const gpu::Tensor& rgb);
  // TemporalFix's pass waits for the SPAN reuse decision (settle): nothing reads the stabilized frame before
  // it. Except DistilDRBA, Smooth and GMFSS, which read frames ahead.
  bool defers() const;
  // The deferred pass of the current frame into its buffer, or, for a held drawing whose SPAN is taken over
  // (skip), the copy of the previous one: its stabilized frame is not shown.
  std::expected<void, Refusal> settle(const DecodedFrame& frame, bool skip);
  // What the pair decisions (held drawing, SPAN taken over) measure: the raw frame before temporal
  // stabilization when t is one of its outputs still kept, otherwise t itself.
  const gpu::Tensor& decision_source(const gpu::Tensor& t) const;
  const gpu::Tensor& decision_source(const gpu::Tensor&& t) const = delete;  // it may be handed back
  void log() const;

 private:
  std::expected<bool, Refusal> ingest_plain(const DecodedFrame& frame, gpu::IngestSpec spec,
                                            const gpu::Tensor& rgb);
  // Debands the frame ingested into rgb if wants_deband(); true if it is.
  std::expected<bool, Refusal> deband(const gpu::Tensor& rgb);
  // Deband before SPAN (KernelOps::deband): wanted when the grade runs, with SPAN, DistilDRBA included.
  bool wants_deband() const;

  StageShared& shared_;
  const UpscaleSetup& setup_ = shared_.setup;
  std::size_t frames_ahead_ = 0;
  TemporalBuffers buffers_;
  bool deband_op_ = true;  // false if the backend does not have it: the display then keeps its own
};

}  // namespace kirari::app::play
