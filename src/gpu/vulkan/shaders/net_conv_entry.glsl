// The input of a Conv as its products take it: after the LeakyRelu that the engine moved there
// (lower::ConvAttrs::in_slope), whose own pass would read and write the whole image once more. The residual
// and SPAN's gate read their tensors without it.
#ifndef KIRARI_NET_CONV_ENTRY_GLSL
#define KIRARI_NET_CONV_ENTRY_GLSL

layout(constant_id = 48) const float IN_SLOPE = 1.0;  // 1: none; behind the constants of every variant

// v, a variable: a scalar or a vector of S.
#define KIRARI_ENTRY(v, S) (IN_SLOPE == 1.0 ? (v) : max((v), (v) * S(IN_SLOPE)))

float entry(float v) { return KIRARI_ENTRY(v, float); }
vec2 entry(vec2 v) { return KIRARI_ENTRY(v, float); }
vec4 entry(vec4 v) { return KIRARI_ENTRY(v, float); }

#ifdef KIRARI_ENTRY_HALVES  // the includer computes in float16
float16_t entry(float16_t v) { return KIRARI_ENTRY(v, float16_t); }
f16vec2 entry(f16vec2 v) { return KIRARI_ENTRY(v, float16_t); }
uint entry_halves(uint v) { return IN_SLOPE == 1.0 ? v : packFloat2x16(entry(unpackFloat2x16(v))); }
#else
uint entry_halves(uint v) { return IN_SLOPE == 1.0 ? v : packHalf2x16(entry(unpackHalf2x16(v))); }
#endif
// Eight float16 channels, as a tensor stores them.
uvec4 entry_halves(uvec4 v) {
  return uvec4(entry_halves(v.x), entry_halves(v.y), entry_halves(v.z), entry_halves(v.w));
}

#endif  // KIRARI_NET_CONV_ENTRY_GLSL
