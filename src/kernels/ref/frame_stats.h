// Reference of an image's analysis for the grade (kernels/spec/frame_stats.h). Also linked into the player:
// the shot pre-analysis (media/shot_probe.cpp) measures through it, and frame_stats_of derives the
// measurements from the GPU kernel's counts.
#pragma once

#include <cstdint>

#include "kernels/image.h"
#include "kernels/spec/frame_stats.h"

namespace kirari::kernels::ref {

// The decoded R'G'B' signal in cd/m², in the source's primaries.
Rgb frame_nits(const Rgb& encoded, FrameTransfer transfer);
// I of ICtCp (BT.2100) of a linear color in cd/m² on the BT.2020 primaries.
float ictcp_i(const Rgb& bt2020_nits);

// What frame_counts counts: everything, or what the shots read (media/shot_cutter.h). maxRGB, I, the bright
// area, the highlights and the skin then stay at 0: they take two thirds of the time.
enum class FrameCount : std::uint8_t { All, Shots };

// The counts over the grid of points of rgb (at least 2 × 2). DimensionOutOfRange otherwise.
Result<FrameCounts> frame_counts(const RgbImage& rgb, FrameTransfer transfer,
                                 FrameCount wanted = FrameCount::All);
// The measurements, from the counts (of the reference or of the kernel).
FrameStats frame_stats_of(const FrameCounts& counts);

}  // namespace kirari::kernels::ref
