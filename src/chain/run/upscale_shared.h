// What the objects of the gpu stage share (upscale_stage.h wires them): the settings it was started with, the
// engines that serve the current shot, the backend lane of the following work and the two working frames of
// the current pair. Everything else belongs to one object.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>

#include "chain/run/source_frames.h"
#include "chain/run/upscale_setup.h"
#include "chain/run/upscale_shot.h"
#include "core/frame.h"
#include "gpu/backend.h"
#include "gpu/lanes.h"

namespace kirari::app::play {

// Backend lane (gpu/lanes.h) of the following work: ingestion and measurements on Measure, SPAN and ring
// writes on Upscale (ring writes signal in order on a single queue), RIFE, DistilDRBA and warp on
// Interpolate. The backend orders the lanes from the tensors read and written.
class StageLane {
 public:
  explicit StageLane(const UpscaleSetup& setup) : backend_(*setup.backend), one_lane_(setup.one_lane) {}
  void use(gpu::Lane lane) {
    lane_ = one_lane_ ? gpu::Lane::Upscale : lane;
    backend_.use_lane(lane_);
  }
  gpu::Lane now() const { return lane_; }

 private:
  gpu::Backend& backend_;
  bool one_lane_;  // UpscaleSetup::one_lane
  gpu::Lane lane_ = gpu::Lane::Upscale;
};

// The k-th frame behind the head (RingStage::next); nullptr: none in the same epoch.
using NextFrame = std::function<const DecodedFrame*(std::size_t)>;

struct StageShared {
  StageShared(UpscaleSetup from, NextFrame behind)
      : setup(std::move(from)), engines(setup), lane(setup), next(std::move(behind)) {}
  StageShared(const StageShared&) = delete;
  StageShared& operator=(const StageShared&) = delete;
  StageShared(StageShared&&) = delete;
  StageShared& operator=(StageShared&&) = delete;
  ~StageShared() = default;
  // Measured latency of the output frames (FrameLatency); 0 without a measurement.
  std::int64_t latency_us() const { return setup.live ? setup.live->latency().us() : 0; }

  UpscaleSetup setup;
  ShotEngines engines;
  StageLane lane;
  SourceFrames frames;
  NextFrame next;
};

}  // namespace kirari::app::play
