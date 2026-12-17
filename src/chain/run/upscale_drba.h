// DistilDRBA's frames, pair measurements and tensors in the GPU stage (upscale_drba.cpp).
#pragma once

#include <cstdint>
#include <memory>
#include <optional>

#include "core/frame.h"
#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

// DistilDRBA: the frame before the pair and the one after, at the working size, each valid if nothing
// separates it from the pair (same epoch, no cut); the two inputs of the graph; the measurements of (b,
// next), kept for the next pair.
struct DrbaBuffers {
  std::unique_ptr<gpu::TensorBuffer> before;
  std::unique_ptr<gpu::TensorBuffer> after;
  std::unique_ptr<gpu::TensorBuffer> pair01;  // 1 × 7 × ph × pw
  std::unique_ptr<gpu::TensorBuffer> pair12;
  std::unique_ptr<gpu::TensorBuffer> flow;  // variante mouvement : 1 × 4 × ph × pw
  std::unique_ptr<gpu::TensorBuffer> mask;  // 1 × 1 × ph × pw
  // The two frames whose RGB planes pair01 and pair12 hold: on the same trio, only the instant changes
  // (rife_time), including when the next pair took the three buffers over as they are.
  struct Filled {
    const gpu::Tensor* first = nullptr;
    const gpu::Tensor* second = nullptr;
  };
  Filled filled01;
  Filled filled12;
  bool time_only = true;  // false if the backend refuses rife_time
  bool before_ok = false;
  bool after_ok = false;
  bool after_held = false;  // (b, after) is a held drawing: the instants after ½ are b
  bool continuous = false;  // the current pair follows the previous one without a cut, measurements taken
  std::optional<SourceId> after_id;
  bool after_debanded = false;  // the frame after, ingested ahead, was debanded
  std::uint32_t after_epoch = 0;
  gpu::Reduction after_reduce;                  // the downscale of its ingestion: changed live, redone
  std::optional<gpu::PairScores> after_scores;  // mesures de (b, after), si prises
  // Measurement of (b, after) started without waiting (scores_start): read back at the first output that
  // needs it, or at the arrival of after, the GPU having then finished.
  std::optional<std::uint64_t> after_ticket;
  SourceId ticket_left;
  SourceId ticket_right;
  // The dates of the measured pair (b, after) and of the bridge pair: the cut is judged as for (a, b), with
  // the pre-analysis shots.
  std::int64_t left_pts_us = kNoPts;
  std::int64_t right_pts_us = kNoPts;
  std::int64_t bridge_left_pts_us = kNoPts;
  std::int64_t bridge_right_pts_us = kNoPts;
  // Frame skipped for being late (passed): already ingested as after, it stays the frame before the pair that
  // follows the resume. bridge: to measure against the resume frame; bridge_ticket: this measurement, read
  // back at the arrival of the frame after.
  bool bridge = false;
  // Motion variant estimated smaller: before and after downscaled, like small_ for a and b; small_taken: b's
  // downscaled copy comes from small_after, without a new ingestion.
  std::unique_ptr<gpu::TensorBuffer> small_before;
  std::unique_ptr<gpu::TensorBuffer> small_after;
  bool small_taken = false;
  std::optional<std::uint64_t> bridge_ticket;
  std::uint64_t runs = 0;
  std::uint64_t edges = 0;  // passes without the frame on one side (start, cut, end)
  std::uint64_t held = 0;   // instants returned without a pass: the side of the pair is a held drawing
};

}  // namespace kirari::app::play
