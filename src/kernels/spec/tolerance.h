// Tolerances: how far a port (CUDA, GLSL, Metal) or the reference may depart from an exact result. A golden
// compares each port with the CPU reference within these bounds, the port and the reference receiving the
// same inputs. Each bound is checked by a test in tests/unit/kernels/; those of the ports by
// tolerance_test.cpp, against a simulated port that contracts each a × b + c into an FMA and stores its
// tensors in fp16.
#pragma once

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

namespace kirari::kernels::tolerance {

// A port's fp16 RGB tensor against the float reference, for a value in [0, 2]: one fp16 step at 1.0 (fp16
// rounding and the port's FMA contraction).
inline constexpr float kRgbF16 = 1.0F / 1024.0F;

// A port's quantized output against the reference, with identical float input: one code at most (in 10-bit
// steps for P010). Ties at 0.5 flip when the port contracts into FMA.
inline constexpr int kCode = 1;

// YUV → RGB → YUV round trip in the reference: exact in 16-bit 4:4:4, limited or full range; in 4:2:0 (8, 10
// and 16 bits), exact in luma, and in chroma if it is uniform.
inline constexpr int kRoundTrip = 0;

// Sum of the weights of a resampling table stored in float.
inline constexpr float kWeightSum = 1e-6F;

// Uniform image resampled: relative deviation from the original value.
inline constexpr float kConstantImage = 2e-6F;

// Float transfer functions against the formula in double: |f − d| ≤ rel |d| + abs × peak. The PQ EOTF sets
// the relative bound: near 10,000 cd/m², the denominator c2 − c3 p loses seven bits by cancellation, then the
// exponent 1/m1 multiplies the error by 6.3. 5.8e-5 is measured in float at e = 0.9988; the inverse and the
// other curves stay under 2e-5.
inline constexpr double kTransferRelative = 1e-4;
inline constexpr double kTransferAbsolute = 1e-6;

// Primaries matrices stored in float against double.
inline constexpr double kMatrixFloat = 1e-7;

// Scene-cut score: the reduction order is free on the GPU.
inline constexpr double kSceneScoreRelative = 1e-4;

// A port's warp and blend against the reference, with identical fp16 tensors: FMA contraction and fp16
// output, checked at t = 1/2. At other instants, the margin must also absorb approximate logf and expf.
// Checked for the GLSL port on lavapipe at instants 0.25, 0.3, 0.7 and 0.75, kept poses included
// (tests/unit/vk_compute/warp_test.cpp). The CUDA golden (tests/unit/backend_cuda/backend_motion_test.cpp)
// still compares with a literal 2e-3 of its own.
inline constexpr float kWarp = 2.0F / 1024.0F;

}  // namespace kirari::kernels::tolerance

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
