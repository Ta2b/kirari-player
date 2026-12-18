// Specialization constants shared by the direct Conv (net_conv.glsl) and the sum of its slices of K
// (net_conv_reduce.comp): same identifiers, same list sent by the lowering.
#include "net_conv_shape.glsl"
layout(constant_id = 30) const uint QUADS = 1;
layout(constant_id = 32) const uint PIX = 1;  // 31: the workgroup size
layout(constant_id = 33) const uint SPACE = 0;      // fused DepthToSpace: blocks of SPACE × SPACE
layout(constant_id = 34) const uint SPACE_CRD = 0;  // 1: CRD order, 0: DCR
layout(constant_id = 35) const float IN_Q = 0.0;    // > 0: x rounded to the INT8 grid of this scale
layout(constant_id = 36) const float OUT_Q = 0.0;   // > 0: result rounded likewise, after the bias
// Split of K: SPLIT slices of the input channels, each in its workgroup; the partial sums go into the work
// buffer (binding 6), net_conv_reduce adds them and applies the epilogue.
layout(constant_id = 37) const uint SPLIT = 1;
