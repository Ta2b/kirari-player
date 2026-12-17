// Functions of kernels/spec.h shared by the kernels, written in the order of the specification's formulas.
// "precise" forbids contraction into FMA: the roundings stay those of the CPU reference in kernels/ref/.
// Included after kirari_kernels_spec.glsl.
#ifndef KIRARI_COMMON_GLSL
#define KIRARI_COMMON_GLSL

// mirror_index (spec/resample.h): mirror by half-sample symmetry (the edge is repeated: −1 → 0, n → n − 1),
// then clamp.
int mirror_index(int i, int n) {
  i = i < 0 ? -i - 1 : i;
  i = i >= n ? 2 * n - 1 - i : i;
  return i < 0 ? 0 : (i >= n ? n - 1 : i);
}

// v clamped to [lo, hi]; NaN gives lo, like fmaxf (clamp() is undefined for NaN).
float bounded(float v, float lo, float hi) {
  return v > lo ? (v < hi ? v : hi) : lo;
}

// quantize (spec/color.h): code = clamp(roundEven(raw / qdiv), 0, qmax) × qdiv, q = (qdiv, qmax). NaN and
// negative values give 0, beyond qmax gives qmax.
uint quantize(float raw, vec2 q) {
  precise float x = raw / q.x;
  precise float code = x >= q.y ? q.y : (x > 0.0 ? roundEven(x) : 0.0);
  return uint(code * q.x);
}

// unorm16 (spec/color.h): trunc(clamp(v, 0, 1) × 65535 + 0.5); NaN gives 0.
uint unorm16(float v) {
  float unit = bounded(v, 0.0, 1.0);
  precise float biased = unit * KIRARI_UNORM16_MAX + 0.5;
  return uint(biased);
}

#endif  // KIRARI_COMMON_GLSL
