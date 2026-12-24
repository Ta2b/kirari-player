// Whether libplacebo's HDR peak detection runs for the shown frame, and whether the presenting thread waits
// for it. Without delay libplacebo reads the measured peak back on the host (pl_buf_read,
// shaders/colorspace.c) before the frame that was measured is submitted; it only skips the measurement itself
// when the transfer's nominal peak (10,000 nits in PQ) fits under the target's, which never happens. Measured
// on the playback path, a wait at each new frame (loaded CUDA chain, RTX 4070 Ti, 165 Hz, HDR10): render
// p50/p99 2.7/21 ms with it, 0.2/0.6 ms without; display drops 167 to 272 against 108 over 20 s.
#pragma once

#include <cstdint>
#include <optional>

#include <libplacebo/colorspace.h>

#include "core/ring.h"
#include "core/types.h"

namespace kirari::app::play {

// The HDR10 space the output announces (match_kwin: --hdr-metadata): the content's peak and MaxFALL. With
// max_nits at 0, plain HDR10, whose peak libplacebo fills in with that of the transfer, 10,000 nits. The
// swapchain receives it as a hint; the offscreen target of the bench runs takes it as its own space, so that
// both make the same choices (peak detection below). Pure.
pl_color_space hinted_hdr10(double max_nits, double max_fall);

// False, nothing to measure, the output unchanged: a frame already graded in the exact space of the target
// (PQ bounded at the screen's peak), or an HDR source whose static metadata (MaxCLL and the mastering peak,
// all those it gives) fit under the target's peak: tone mapping has nothing to compress, measured peak or
// not. Otherwise (metadata missing or above the target, SDR output) every frame is measured, and PeakReads
// says which ones wait for it.
bool peak_detection_needed(const pl_color_space& image, const pl_color_space& target,
                           bool graded_before_warp);

// The source a frame shows, or starts from when it is interpolated.
struct PeakSource {
  std::uint32_t epoch = 0;
  SourceId id;
  bool operator==(const PeakSource&) const = default;
};
PeakSource peak_source(const RingFrame& frame);

// The frames whose measurement is waited for: the first one shown of each source, so that a cut is never tone
// mapped with the peak of the shot before it. The interpolated frames that follow it are close to it: each
// takes the peak smoothed up to the frame before it, and its own measurement, read at the next frame, goes on
// feeding the smoothing. At 165 Hz the thread waits 24 times per second instead of 165.
class PeakReads {
 public:
  bool waits(const PeakSource& source);
  // The renderer has forgotten the peak it was smoothing: the next frame is measured first.
  void forget() { last_.reset(); }

 private:
  std::optional<PeakSource> last_;
};

}  // namespace kirari::app::play
