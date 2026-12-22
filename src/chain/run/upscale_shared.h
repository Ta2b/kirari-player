// What the objects of the gpu stage share (upscale_stage.h wires them): the settings it was started with, the
// backend lane of the following work and the two working frames of the current pair. Everything else belongs
// to one object: SPAN, RIFE, DistilDRBA, GMFSS, TemporalFix…
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <utility>

#include "chain/run/upscale_setup.h"
#include "core/frame.h"
#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/kernel_ops.h"
#include "gpu/lanes.h"

namespace kirari::app::play {

// An F16 1 × channels × height × width tensor.
inline std::expected<void, Refusal> alloc_planes(gpu::Backend& backend,
                                                 std::unique_ptr<gpu::TensorBuffer>& into, int channels,
                                                 int width, int height) {
  auto tensor = backend.alloc_tensor(gpu::TensorType::F16, gpu::Shape{.dims = {1, channels, height, width}});
  if (!tensor) return std::unexpected(std::move(tensor.error()));
  into = std::move(*tensor);
  return {};
}

// --- Lane ---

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

// --- Working frames ---

// A source on the device.
struct WorkFrame {
  std::unique_ptr<gpu::TensorBuffer> rgb;  // at the working size
  // At RIFE's size, if smaller (not "small": a Windows macro).
  std::unique_ptr<gpu::TensorBuffer> reduced;
  // The frame RIFE and the pair measurements work on: the downscaled one if there is one.
  const gpu::Tensor& at_rife() const { return reduced ? reduced->tensor() : rgb->tensor(); }
};

// A source as the decisions know it.
struct SourceAt {
  std::int64_t pts_us = 0;
  SourceId id;
  std::uint32_t epoch = 0;
};

// Two working frames, in turn: the current one has just been ingested, the other is the previous one (valid
// if previous is set).
class SourceFrames {
 public:
  // The other buffer becomes the current one, for a new frame at the head.
  void arrive(const DecodedFrame& frame) {
    current_ ^= 1U;
    renumber();
    head = SourceAt{.pts_us = frame.pts_us, .id = frame.id, .epoch = frame.epoch};
  }
  // The current buffer holds another frame.
  void renumber() { serials_[current_] = ++last_serial_; }
  // The head becomes the frame before the next pair.
  void close_pair() { previous = head; }
  bool follows(const DecodedFrame& frame) const { return previous && previous->epoch == frame.epoch; }

  std::uint32_t current() const { return current_; }
  WorkFrame& now() { return frames_[current_]; }
  const WorkFrame& now() const { return frames_[current_]; }
  WorkFrame& before() { return frames_[current_ ^ 1U]; }
  const WorkFrame& before() const { return frames_[current_ ^ 1U]; }
  std::array<WorkFrame, 2>& both() { return frames_; }
  // Number of the frame each buffer holds, new at each ingestion: equal numbers are the same pixels.
  std::uint64_t serial_now() const { return serials_[current_]; }
  std::uint64_t serial_before() const { return serials_[current_ ^ 1U]; }

  SourceAt head;                     // the current frame
  bool debanded = false;             // it was debanded
  std::optional<SourceAt> previous;  // the frame before it, if the pair exists

 private:
  std::array<WorkFrame, 2> frames_;
  std::uint32_t current_ = 0;
  std::array<std::uint64_t, 2> serials_{};
  std::uint64_t last_serial_ = 0;
};

// The k-th frame behind the head (RingStage::next); nullptr: none in the same epoch.
using NextFrame = std::function<const DecodedFrame*(std::size_t)>;

struct StageShared {
  StageShared(UpscaleSetup from, NextFrame behind)
      : setup(std::move(from)), lane(setup), next(std::move(behind)) {}
  StageShared(const StageShared&) = delete;
  StageShared& operator=(const StageShared&) = delete;
  StageShared(StageShared&&) = delete;
  StageShared& operator=(StageShared&&) = delete;
  ~StageShared() = default;
  UpscaleSetup setup;
  StageLane lane;
  SourceFrames frames;
  NextFrame next;
};

}  // namespace kirari::app::play
