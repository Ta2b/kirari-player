// The grade before the warp (always taken, without a setting): the source frame out of SPAN, or without SPAN
// its copy at the working size, is graded once, in place, before RIFE's warp draws the intermediate frames
// from it. With RIFE ×8, the grade runs once per source instead of eight times.
//
// The upscaling stage (upscale_stage.h) calls grade() right after SPAN, on its own thread: the tensor is
// written into an image with the same protocol as the ring (core/ring.h), graded by libplacebo off-screen
// with the parameters the display applies at that instant, then read back into the same tensor
// (KernelOps::read_ring). The warp then blends graded frames, and the display shows them as they are
// (RingFrame::graded).
//
// What changes in the image: the grade of an intermediate frame is the blend of the grades of its two sources
// instead of the grade of their blend; a setting changed while paused only shows at the next source frame;
// the shot parameters are those of the display at the time of upscaling, about one source frame earlier.
// HDR10 and SDR outputs: in SDR, the highlight headroom changes at the shot cut, but only above the surface
// white, and the first source of a shot cannot be told apart (docs/anime-hdr.md).
#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>

#include <libplacebo/colorspace.h>

#include "core/frame.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"
#include "render/cube_lut.h"
#include "render/grade.h"
#include "render/grade_params.h"

namespace kirari::app::play {

// What the display applies at its last presentation, published for the upscaling thread.
struct SourceGradeState {
  // The output's grade; nothing: no grade before the warp now (grade off or missing, SDR output, HDR source,
  // Anime4K in use).
  std::optional<render::GradeParams> params;
  std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots> looks;
  std::optional<render::Grade::KwinMatch> kwin;
  pl_color_space source{};  // the color of the ring frames
  pl_color_space target{};  // the output's: the graded frames are in it
  // target's serial, changed with it (RingFrame::graded): the display tags each graded frame with the output
  // it was graded for.
  std::uint32_t output = 0;
  bool deband = false;   // libplacebo debanding, without grain (the display's, under the grade)
  std::string_view off;  // without params: why, for the final log of the grade before the warp
};

class SourceGradeShare {
 public:
  void put(SourceGradeState state) {
    const std::scoped_lock lock(mutex_);
    state_ = std::move(state);
  }
  SourceGradeState get() const {
    const std::scoped_lock lock(mutex_);
    return state_;
  }
  bool available() const {
    const std::scoped_lock lock(mutex_);
    return state_.params.has_value();
  }

 private:
  mutable std::mutex mutex_;
  SourceGradeState state_;
};

// The graded source: its epoch and its pts.
struct GradedSource {
  std::uint32_t epoch = 0;
  std::int64_t pts_us = kNoPts;
};

class SourceGrader {
 public:
  SourceGrader() = default;
  SourceGrader(const SourceGrader&) = delete;
  SourceGrader& operator=(const SourceGrader&) = delete;
  SourceGrader(SourceGrader&&) = delete;
  SourceGrader& operator=(SourceGrader&&) = delete;
  virtual ~SourceGrader() = default;
  virtual bool available() const { return false; }
  // rgb (planar RGB the size of the ring slots, SPAN's output) graded in place, on the backend's current
  // lane. Graded: the serial of the output it was graded for (SourceGradeState::output); 0: nothing to grade
  // now, the frame stays as is and the display will grade it.
  // Refusal: the backend without read_ring, a refused image or render; the stage then stops grading, and the
  // display takes the grade back. debanded: the source was debanded before SPAN (KernelOps::deband),
  // libplacebo does not deband it a second time. source: the epoch and pts of the frame.
  virtual std::expected<std::uint32_t, Refusal> grade(gpu::KernelOps& ops, const gpu::Tensor& rgb,
                                                      bool debanded, const GradedSource& source) = 0;
};

}  // namespace kirari::app::play
