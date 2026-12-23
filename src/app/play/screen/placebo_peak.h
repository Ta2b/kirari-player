// Whether libplacebo's HDR peak detection runs for the shown frame. Without delay it reads the measured peak
// back on the host (pl_buf_read, shaders/colorspace.c) on the presenting thread at each new frame; libplacebo
// itself only skips it when the transfer's nominal peak (10,000 nits in PQ) fits under the target's, which
// never happens. Measured on the playback path (loaded CUDA chain, RTX 4070 Ti, 165 Hz, HDR10): render
// p50/p99 2.7/21 ms with it, 0.2/0.6 ms without; display drops 167 to 272 against 108 over 20 s.
#pragma once

#include <libplacebo/colorspace.h>

namespace kirari::app::play {

// The HDR10 space the output announces (match_kwin: --hdr-metadata): the content's peak and MaxFALL. With
// max_nits at 0, plain HDR10, whose peak libplacebo fills in with that of the transfer, 10,000 nits. The
// swapchain receives it as a hint; the offscreen target of the bench runs takes it as its own space, so that
// both make the same choices (peak detection below). Pure.
pl_color_space hinted_hdr10(double max_nits, double max_fall);

// False, nothing to measure, the output unchanged: a frame already graded in the exact space of the target
// (PQ bounded at the screen's peak), or an HDR source whose static metadata (MaxCLL and the mastering peak,
// all those it gives) fit under the target's peak: tone mapping has nothing to compress, measured peak or
// not. Otherwise (metadata missing or above the target, SDR output) the measurement stays, synchronous: a
// delayed one would lag a frame behind at each cut.
bool peak_detection_needed(const pl_color_space& image, const pl_color_space& target,
                           bool graded_before_warp);

}  // namespace kirari::app::play
