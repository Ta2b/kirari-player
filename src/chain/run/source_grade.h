// The grade before the warp (always taken, without a setting): the source frame out of SPAN, or without SPAN
// its copy at the working size, is graded once, in place, before RIFE's warp draws the intermediate frames
// from it. With RIFE ×8, the grade runs once per source instead of eight times.
//
// The upscaling stage (upscale_stage.h) calls grade() at the first use of SPAN's output, on its own thread:
// the frame is written into an image with the same protocol as the ring (core/ring.h), by SPAN itself when it
// leaves ahead (feed), graded by libplacebo off-screen with the parameters the display applies at that
// instant, then read back into the tensor (KernelOps::read_ring). The warp then blends graded frames, and the
// display shows them as they are (RingFrame::graded).
//
// What changes in the image: the grade of an intermediate frame is the blend of the grades of its two sources
// instead of the grade of their blend; a setting changed while paused only shows at the next source frame;
// the shot parameters are those of the display at the time of upscaling, about one source frame earlier. The
// flash limiter and sharpening stay on the display, after this grade: in PQ, they work on the source's light
// through its curve (render/grade_curve.h).
// HDR10 and SDR outputs: in SDR, the highlight headroom changes at the shot cut, but only above the surface
// white, and the first source of a shot cannot be told apart (docs/anime-hdr.md).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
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

// The same grade for a drawing already graded, apart from what follows the scene: the light of a shot glides
// over many frames, and each of its steps would upscale a held drawing again.
inline bool same_settings(const SourceGradeState& a, const SourceGradeState& b) {
  if (a.output != b.output || a.deband != b.deband || a.kwin != b.kwin || a.looks != b.looks ||
      a.params.has_value() != b.params.has_value())
    return false;
  if (!a.params || !b.params) return true;
  render::GradeParams at_b = *b.params;
  at_b.fs_apl = a.params->fs_apl;
  at_b.fs_series = a.params->fs_series;
  at_b.tm_top = a.params->tm_top;
  return *a.params == at_b;
}

class SourceGradeShare {
 public:
  void put(SourceGradeState state) {
    const std::scoped_lock lock(mutex_);
    if (!same_settings(state_, state)) ++revision_;
    state_ = std::move(state);
  }
  SourceGradeState get() const {
    const std::scoped_lock lock(mutex_);
    return state_;
  }
  // Moves when the settings do (same_settings).
  std::uint64_t revision() const {
    const std::scoped_lock lock(mutex_);
    return revision_;
  }

 private:
  mutable std::mutex mutex_;
  SourceGradeState state_;
  std::uint64_t revision_ = 0;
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
  // rgb (planar RGB the size of the ring slots, SPAN's output) graded in place, on the backend's current
  // lane. Graded: the serial of the output it was graded for (SourceGradeState::output); 0: nothing to grade
  // now, the frame stays as is and the display will grade it.
  // Refusal: the backend without read_ring, a refused image or render; the stage then stops grading, and the
  // display takes the grade back. debanded: the source was debanded before SPAN (KernelOps::deband),
  // libplacebo does not deband it a second time. source: the epoch and pts of the frame.
  virtual std::expected<std::uint32_t, Refusal> grade(gpu::KernelOps& ops, const gpu::Tensor& rgb,
                                                      bool debanded, const GradedSource& source) = 0;
  // The frame of the next grade(), given ahead: write queues it, on the backend's current lane, into the
  // image that the grade reads. The host then waits for that writing alone, and what the backend queues
  // behind it keeps the card at work meanwhile. grade() no longer reads rgb, which only receives the graded
  // frame: a frame that it leaves ungraded, or refuses, is to be computed again. False: nothing to grade now,
  // or no image; write was not called.
  using Write = std::function<std::expected<void, Refusal>(const gpu::RingTarget&)>;
  virtual std::expected<bool, Refusal> feed(int /*width*/, int /*height*/, const Write& /*write*/) {
    return false;
  }
  // The settings grade() would apply now: another number, and a frame graded before is not up to date.
  virtual std::uint64_t revision() const { return 0; }
};

}  // namespace kirari::app::play
