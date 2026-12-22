// The analysis of the source frames for the grade in the gpu stage (upscale_stage.h): launched on each
// working frame (KernelOps::frame_stats_start), read back without waiting into LiveSettings::scenes.
#pragma once

#include <cstdint>
#include <vector>

#include "chain/run/upscale_setup.h"
#include "core/frame.h"
#include "gpu/tensor.h"
#include "kernels/spec/frame_stats.h"

namespace kirari::app::play {

class SourceAnalysis {
 public:
  explicit SourceAnalysis(const UpscaleSetup& setup) : setup_(setup) {}
  // The finished analyses go to the scenes, then that of frame, ingested into rgb, starts.
  void start(const DecodedFrame& frame, const gpu::Tensor& rgb);
  // The share outside black bars of the last analyzed frame.
  double useful_area() const { return useful_area_; }

 private:
  struct Pending {
    std::uint64_t ticket = 0;
    std::int64_t pts_us = 0;
    kernels::FrameTransfer transfer = kernels::FrameTransfer::Sdr;  // the flash limiter
  };
  const UpscaleSetup& setup_;
  bool possible_ = true;  // false if the backend cannot do it
  double useful_area_ = 1.0;
  std::vector<Pending> pending_;
  std::uint64_t dropped_ = 0;  // abandoned readbacks, logged once
};

}  // namespace kirari::app::play
