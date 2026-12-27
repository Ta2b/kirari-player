// Kernel specification: the contract that each port (CUDA, GLSL, Metal) implements and that the CPU reference
// in kernels/ref/ runs in scalar FP32.
//
// The contract consists of constexpr constants, written formulas and tolerances; the GLSL ports receive the
// same numbers through the header that glsl_spec_header() generates (kernels/glsl.h).
//
// kSpecVersion is a reading marker, not a cache key: it goes into the generated GLSL header (hence into each
// SPIR-V) and into spec_check.comp, but nothing reads it to decide on a cache. What invalidates a cache is
// the content: the SPIR-V embedded for the Vulkan pipelines, the CUDA module shipped with the player, rebuilt
// for every version. It is incremented on a change of formula or constant that a reader of the contract
// should notice; the rule is not checked by CI.
//   1: original contract.
//   2: blend law A = 1, B = 2.591; held block of 16; cut threshold 0.120; pair measurement on the RGB
//      ingested at the source's range (pair_levels); Catmull-Rom clamped by its four central points.
//   3: GMFSS, splat on the grid of its motion (MotionGrid, coverage) and composition at the working size
//      (gmfss_compose).
//   4: removal of GMFSS's grid, coverage, drawn splat, composition and fixed background.
#pragma once

#include "kernels/spec/color.h"        // IWYU pragma: export
#include "kernels/spec/detect.h"       // IWYU pragma: export
#include "kernels/spec/distil_drba.h"  // IWYU pragma: export
#include "kernels/spec/frame_stats.h"  // IWYU pragma: export
#include "kernels/spec/gmfss.h"        // IWYU pragma: export
#include "kernels/spec/gmfss_poses.h"  // IWYU pragma: export
#include "kernels/spec/poses.h"        // IWYU pragma: export
#include "kernels/spec/resample.h"     // IWYU pragma: export
#include "kernels/spec/rife.h"         // IWYU pragma: export
#include "kernels/spec/tolerance.h"    // IWYU pragma: export
#include "kernels/spec/transfer.h"     // IWYU pragma: export
#include "kernels/spec/warp.h"         // IWYU pragma: export
#include "kernels/spec/warp_pan.h"     // IWYU pragma: export

namespace kirari::kernels {

inline constexpr int kSpecVersion = 4;

}  // namespace kirari::kernels
