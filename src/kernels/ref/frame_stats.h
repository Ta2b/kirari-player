// Reference of an image's analysis for the grade (kernels/spec/frame_stats.h). Also linked into the player:
// the shot pre-analysis (media/shot_probe.cpp) measures through it, and frame_stats_of derives the
// measurements from the GPU kernel's counts.
#pragma once

#include "kernels/image.h"
#include "kernels/spec/frame_stats.h"

namespace kirari::kernels::ref {

// The decoded R'G'B' signal in cd/m², in the source's primaries.
Rgb frame_nits(const Rgb& encoded, FrameTransfer transfer);
// I of ICtCp (BT.2100) of a linear color in cd/m² on the BT.2020 primaries.
float ictcp_i(const Rgb& bt2020_nits);

// The counts over the grid of points of rgb (at least 2 × 2). DimensionOutOfRange otherwise.
Result<FrameCounts> frame_counts(const RgbImage& rgb, FrameTransfer transfer);
// The measurements, from the counts (of the reference or of the kernel).
FrameStats frame_stats_of(const FrameCounts& counts);

}  // namespace kirari::kernels::ref
