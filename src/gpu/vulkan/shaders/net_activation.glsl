// Network activations, in the order of gpu::ir::Activation and of the interpreter's computations
// (lower/op_window.cpp, epilogue; op_elementwise.cpp): 0 none, 1 Relu, 2 LeakyRelu, 3 PRelu, 4 Sigmoid, 5
// Tanh, 6 Clip, then, for net_unary only, 7 Reciprocal, 9 FakeQuantInt8 (rounding to the INT8 grid of scale
// alpha, lower/int8.h; 8 stays free), 10 Abs, 11 Neg, 12 Erf. NaN follows C's fmin and fmax for Clip.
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
const uint kActFakeInt8 = 9u;
const uint kActAbs = 10u;
const uint kActNeg = 11u;
const uint kActErf = 12u;
const uint kActSin = 13u;  // GMFlow's position encodings (GMFSS's "pair" graph)
const uint kActCos = 14u;

// x rounded to the nearest integer (even at the midpoint), saturated to [-128, 127], like round_to_int8 of
// lower/int8.h; NaN gives 0 (GLSL's clamp says nothing about NaN).
float round_int8(float x) {
  if (isnan(x)) return 0.0;
  return clamp(roundEven(x), -128.0, 127.0);
}

// The rounding of quantized Convs (ConvAttrs::in_quant and out_quant, lower::quant_round): q > 0, the INT8
// grid of scale q; 0, nothing.
float net_quant(float v, float q) { return q > 0.0 ? round_int8(v / q) * q : v; }

// erf(x), formula 7.1.26 of Abramowitz and Stegun: a difference of at most 1.5e-7, below the rounding of a
// float16 and of the order of that of float (GLSL has no erf).
float net_erf(float x) {
  float a = abs(x);
  float t = 1.0 / (1.0 + 0.3275911 * a);
  float p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  float r = 1.0 - p * exp(-a * a);
  return x < 0.0 ? -r : r;
}

float net_activate(uint act, float v, float alpha, float lo, float hi, float slope) {
  if (act == kActRelu) return v > 0.0 ? v : 0.0;
  if (act == kActLeaky) return v < 0.0 ? v * alpha : v;
  if (act == kActPrelu) return v < 0.0 ? v * slope : v;
  if (act == kActSigmoid) return 1.0 / (1.0 + exp(-v));
  if (act == kActReciprocal) return 1.0 / v;
  if (act == kActAbs) return abs(v);
  if (act == kActNeg) return -v;
  if (act == kActErf) return net_erf(v);
  // GLSL's sin and cos only guarantee their precision on [-π, π]: the argument is brought back there first.
  if (act == kActSin || act == kActCos) {
    const float r = v - 6.28318530718 * round(v * 0.159154943092);
    return act == kActSin ? sin(r) : cos(r);
  }
  if (act == kActFakeInt8) return round_int8(v / alpha) * alpha;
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
