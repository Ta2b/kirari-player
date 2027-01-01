// Network activations, in the order of gpu::ir::Activation and of the interpreter's computations
// (lower/op_window.cpp, epilogue; op_elementwise.cpp): 0 none, 1 Relu, 2 LeakyRelu, 3 PRelu, 4 Sigmoid, 5
// Tanh, 6 Clip, then, for net_unary only, 7 Reciprocal, 10 Abs, 11 Neg, 12 Erf (8 and 9 stay free). NaN
// follows C's fmin and fmax for Clip.
#ifndef KIRARI_NET_ACTIVATION_GLSL
#define KIRARI_NET_ACTIVATION_GLSL

const uint kActNone = 0u;
const uint kActRelu = 1u;
const uint kActLeaky = 2u;
const uint kActPrelu = 3u;
const uint kActSigmoid = 4u;
const uint kActTanh = 5u;
const uint kActClip = 6u;
const uint kActReciprocal = 7u;
const uint kActAbs = 10u;
const uint kActNeg = 11u;
const uint kActErf = 12u;
const uint kActSin = 13u;  // GMFlow's position encodings (GMFSS's "pair" graph)
const uint kActCos = 14u;

// erf(x), formula 7.1.26 of Abramowitz and Stegun: a difference of at most 1.5e-7, below the rounding of a
// float16 and of the order of that of float (GLSL has no erf).
float net_erf(float x) {
  float a = abs(x);
  float t = 1.0 / (1.0 + 0.3275911 * a);
  float p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  float r = 1.0 - p * exp2(-a * a * 1.4426950408889634);
  return x < 0.0 ? -r : r;
}

float net_activate(uint act, float v, float alpha, float lo, float hi, float slope) {
  if (act == kActRelu) return v > 0.0 ? v : 0.0;
  // Same bits, without the wait for a comparison.
  if (act == kActLeaky) return alpha >= 0.0 && alpha <= 1.0 ? max(v, v * alpha) : (v < 0.0 ? v * alpha : v);
  if (act == kActPrelu) return v < 0.0 ? v * slope : v;
  if (act == kActSigmoid) return 1.0 / (1.0 + exp2(-v * 1.4426950408889634));
  if (act == kActReciprocal) return 1.0 / v;
  if (act == kActAbs) return abs(v);
  if (act == kActNeg) return -v;
  if (act == kActErf) return net_erf(v);
  // GLSL's sin and cos only guarantee their precision on [-π, π]: the argument is brought back there first.
  if (act == kActSin || act == kActCos) {
    const float r = v - 6.28318530718 * round(v * 0.159154943092);
    return act == kActSin ? sin(r) : cos(r);
  }
  // GLSL's tanh can overflow through exp: beyond 15, tanh is 1 in float.
  if (act == kActTanh) return tanh(clamp(v, -15.0, 15.0));
  if (act == kActClip) {
    float low = v > lo || isnan(lo) ? v : lo;
    low = isnan(v) ? lo : low;
    return low < hi || isnan(hi) ? low : hi;
  }
  return v;
}

#endif  // KIRARI_NET_ACTIVATION_GLSL
