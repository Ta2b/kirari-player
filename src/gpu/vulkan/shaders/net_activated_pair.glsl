// The activations of net_activation.glsl on two halves at once (or two floats, with KIRARI_PAIRS_OF_FLOATS), of the outputs of a Conv and of its input
// (net_conv_entry.glsl): what the kernels on packed halves share. Included after net_conv_shape.glsl (ACT, ALPHA, LO,
// HI) and net_tensor.glsl, where SIGNS, a constant of the kernel, says that a LeakyRelu goes by the signs: NVIDIA's
// cards have no maximum of packed halves.
#ifndef KIRARI_NET_ACTIVATED_PAIR_GLSL
#define KIRARI_NET_ACTIVATED_PAIR_GLSL

#include "net_activation.glsl"
#ifdef KIRARI_PAIRS_OF_FLOATS  // the includer computes in float
#include "net_conv_entry.glsl"

vec2 entry_pair(vec2 v) { return entry(v); }

vec2 activated(vec2 v) {
  if (ACT == kActNone) return v;
  return vec2(net_activate(ACT, v.x, ALPHA, LO, HI, 0.0), net_activate(ACT, v.y, ALPHA, LO, HI, 0.0));
}
#else
#define KIRARI_ENTRY_HALVES
#include "net_conv_entry.glsl"

// A slope below 1.
f16vec2 leaky(f16vec2 v, float slope) {
  if (SIGNS == 0u) return max(v, v * float16_t(slope));
  // Each half times 1, or the slope below zero: what is positive stays exact. By the mean of the slopes and |v|, two
  // instructions less, the positive values are rounded once more: 1 to 2 dB less on RIFE's images.
  const uint one = 0x3c00u, below = packFloat2x16(v) >> 15u & 0x10001u;
  return v * unpackFloat2x16(one * 0x10001u - below * (one - packHalf2x16(vec2(slope, 0.0))));
}

f16vec2 entry_pair(f16vec2 v) { return IN_SLOPE == 1.0 ? v : leaky(v, IN_SLOPE); }

f16vec2 activated(f16vec2 v) {
  if (ACT == kActNone) return v;
  if (ACT == kActRelu && SIGNS == 0u) return max(v, f16vec2(0.0));
  if ((ACT == kActLeaky && ALPHA >= 0.0 && ALPHA <= 1.0) || ACT == kActRelu)
    return leaky(v, ACT == kActRelu ? 0.0 : ALPHA);
  return f16vec2(to_half(net_activate(ACT, float(v.x), ALPHA, LO, HI, 0.0)),
                 to_half(net_activate(ACT, float(v.y), ALPHA, LO, HI, 0.0)));
}
#endif

#endif  // KIRARI_NET_ACTIVATED_PAIR_GLSL
