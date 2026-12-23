// The two working frames of the current pair in the gpu stage (upscale_stage.h): their tensors, and what the
// stage knows of each source (its date, its identifier, its epoch, and what the display needs to show it).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <utility>

#include "core/frame.h"
#include "core/types.h"
#include "gpu/backend.h"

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

// pts(b) − pts(a), or 0 if either frame has no timestamp.
constexpr std::int64_t pts_gap_us(std::int64_t a_us, std::int64_t b_us) {
  return a_us != kNoPts && b_us != kNoPts ? b_us - a_us : 0;
}

// A source on the device.
struct WorkFrame {
  std::unique_ptr<gpu::TensorBuffer> rgb;  // at the working size
};

// A source as the stage knows it.
struct SourceAt {
  std::int64_t pts_us = 0;
  SourceId id;
  std::uint32_t epoch = 0;
  std::int64_t file_us = kNoPts;  // DecodedFrame::file_us
  std::shared_ptr<const Av1Grain> grain;
  double sample_aspect = 0.0;  // its pixel shape (width / height); 0: it does not say
  bool debanded = false;       // at ingestion, which follows source_at
};
inline SourceAt source_at(const DecodedFrame& frame) {
  return {.pts_us = frame.pts_us,
          .id = frame.id,
          .epoch = frame.epoch,
          .file_us = frame.file_us,
          .grain = frame.grain,
          .sample_aspect = frame.sar_num > 0 ? static_cast<double>(frame.sar_num) / frame.sar_den : 0.0};
}
// The instant that dates it among the shots (core/frame.h).
constexpr std::int64_t shot_us(const SourceAt& source) {
  return source.file_us != kNoPts ? source.file_us : source.pts_us;
}
// The instant of the file shown at pts_us between a and b; kNoPts if they have none.
constexpr std::int64_t file_between(const SourceAt& a, const SourceAt& b, std::int64_t pts_us) {
  if (a.file_us == kNoPts || b.file_us == kNoPts || b.pts_us <= a.pts_us) return kNoPts;
  const double t = static_cast<double>(pts_us - a.pts_us) / static_cast<double>(b.pts_us - a.pts_us);
  return a.file_us +
         static_cast<std::int64_t>(std::clamp(t, 0.0, 1.0) * static_cast<double>(b.file_us - a.file_us));
}

// Two working frames, in turn: the current one has just been ingested, the other is the previous one (valid
// if previous is set).
class SourceFrames {
 public:
  // The other buffer becomes the current one, for a new frame at the head.
  void arrive(const DecodedFrame& frame) {
    current_ ^= 1U;
    renumber();
    head = source_at(frame);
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
  std::optional<SourceAt> previous;  // the frame before it, if the pair exists

 private:
  std::array<WorkFrame, 2> frames_;
  std::uint32_t current_ = 0;
  std::array<std::uint64_t, 2> serials_{};
  std::uint64_t last_serial_ = 0;
};

}  // namespace kirari::app::play
