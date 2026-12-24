// Two outputs of the same tensor compared on the host, on the bytes that the card wrote: a layer against its
// direct kernel (tune/autotune.h), the network against its float twin (tune/gate.h). At the first opening of
// SPAN at 1080p, 23 layers of 25 million values each: converted by blocks (kernels/ref/half.h), on a few
// threads.
#pragma once

#include <cstddef>
#include <span>

#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// A tensor's bytes, read as floats. Outside float16 and float, no values.
struct OutputBytes {
  std::span<const std::byte> bytes;
  lower::DataType type = lower::DataType::F32;

  std::size_t values() const;
};

// Does the output of a variant agree with the reference's, at the tolerance of its precision? Float sums at 1
// % of the largest value of the reference plus 1 % of the value; reduced precision (low_precision) at 3 %
// plus 2 % (float16 sums of direct_f16p). A NaN only agrees with a NaN.
bool agrees(OutputBytes out, OutputBytes reference, bool low);

// What separates two outputs, added up over their values.
struct Gap {
  double squared = 0.0;  // the squares of the differences,
  double energy = 0.0;   // those of the reference's values
  double peak = 0.0;     // its largest magnitude
  bool out_finite = true;
  bool reference_finite = true;
};
Gap output_gap(OutputBytes out, OutputBytes reference);

}  // namespace kirari::gpu::vk::net
