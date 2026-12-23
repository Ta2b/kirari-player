// Measurements ahead in the gpu stage (upscale_stage.h): when the next frame is already waiting behind the
// current one, it is ingested and measured against it before the work of the current pair. At its arrival,
// the frame then only waits for that measurement, long finished, and not for the whole GPU queue: the host
// queues the next pair while the GPU finishes this one. Not with DistilDRBA, which already reads the next
// frame (upscale_drba.h).
//
// Three working frames rotate without copying: the previous one and the current one (SourceFrames), and the
// next one, here.
#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <utility>

#include "chain/run/upscale_shared.h"
#include "chain/run/upscale_temporal.h"
#include "core/frame.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

class LookAhead {
 public:
  LookAhead(StageShared& shared, TemporalIngest& ingest) : shared_(shared), ingest_(ingest) {}
  std::expected<void, Refusal> allocate();

  // The frame already ingested ahead becomes the current one; false otherwise.
  bool take(const DecodedFrame& frame, const gpu::IngestSpec& spec);
  // The next frame, if it is waiting, ingested and measured against frame. The measurement is only launched
  // if it can be used: always, or when interpolation runs on the next pair; scores does it on demand
  // otherwise.
  std::expected<void, Refusal> look(const DecodedFrame& frame, const gpu::IngestSpec& spec, bool always);
  // The pair measurements (previous frame, current frame): launched ahead if they were.
  std::expected<gpu::PairScores, Refusal> scores();
  // They were: reading them back costs the host nothing more.
  bool measured() const;
  // Smooth, before look: the next frame ingested and measured, its measurements read back at once and kept
  // for scores; nothing if none was launched.
  std::expected<std::optional<gpu::PairScores>, Refusal> scores_at_once(const DecodedFrame& frame,
                                                                        const gpu::IngestSpec& spec);
  // Another engine takes the next frame: its measurement is read back, and it will be ingested again.
  std::expected<void, Refusal> forget();

  // The frame ingested ahead, if it is.
  const std::optional<SourceId>& id() const { return id_; }
  std::uint32_t epoch() const { return epoch_; }
  const WorkFrame& frame() const { return next_; }
  bool debanded() const { return debanded_; }

 private:
  bool holds(const DecodedFrame& frame, const gpu::Reduction& reduce) const {
    return id_ == frame.id && epoch_ == frame.epoch && reduce_ == reduce;
  }
  std::expected<void, Refusal> measure_next(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                            bool always);
  // Idle interpolation (×1 without Fast mode, hidden window) does not read the next pair's measurement.
  bool next_pair_measured() const;

  StageShared& shared_;
  const UpscaleSetup& setup_ = shared_.setup;
  SourceFrames& frames_ = shared_.frames;
  TemporalIngest& ingest_;
  WorkFrame next_;
  std::optional<SourceId> id_;
  std::uint32_t epoch_ = 0;
  gpu::Reduction reduce_;
  bool debanded_ = false;
  std::uint64_t ticket_ = 0;  // measurements (left_, id_) launched; 0: none
  SourceId left_;
  bool measures_ = true;                                       // false if the backend has no scores_start
  std::optional<std::pair<SourceId, gpu::PairScores>> taken_;  // (left, measurements read back at once)
};

}  // namespace kirari::app::play
