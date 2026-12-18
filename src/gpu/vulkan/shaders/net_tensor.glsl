// Tensors of the networks run by the Vulkan engine (lower): layout, read and write.
//
// A tensor is seen as rank 4 (n, c, h, w), smaller ranks right-aligned. Two layouts, those of lower/ir.h: 0
// Nchw (row order), 1 Nhwc16 (channels last, their number rounded to cp, a multiple of 16). In the "_f16"
// variant (KIRARI_NET_F16), each buffer is bound twice at the same binding, as float and as float16_t, and
// one specialization constant per tensor says which to read: 0 float, 1 float16. The computation is done in
// float. Included first, before any declaration: it enables an extension.
#ifndef KIRARI_NET_TENSOR_GLSL
#define KIRARI_NET_TENSOR_GLSL

#ifdef KIRARI_NET_F16
#extension GL_EXT_shader_16bit_storage : require
#endif

struct TDesc {
  uint n;
  uint c;
  uint h;
  uint w;
  uint order;  // layout: 0 Nchw, 1 Nhwc16
  uint cp;
};

uint t_index(TDesc d, uint n, uint c, uint y, uint x) {
  if (d.order == 0u) return ((n * d.c + c) * d.h + y) * d.w + x;
  return ((n * d.h + y) * d.w + x) * d.cp + c;
}

// Index, in d (output of a DepthToSpace with b × b blocks, CRD order if crd, DCR otherwise), of element (n,
// c, y, x) of its input of d.c × b² channels; b ≤ 1: t_index(d, n, c, y, x).
uint t_index_space(TDesc d, uint b, bool crd, uint n, uint c, uint y, uint x) {
  if (b <= 1u) return t_index(d, n, c, y, x);
  uint cell = crd ? c % (b * b) : c / d.c;
  uint ch = crd ? c / (b * b) : c % d.c;
  return t_index(d, n, ch, y * b + cell / b, x * b + cell % b);
}

uint t_count(TDesc d) {
  return d.n * d.c * d.h * d.w;
}

// Logical coordinates of element i, in the memory order of d: contiguous writes.
uvec4 t_coords(TDesc d, uint i) {
  uvec4 o;  // (n, c, y, x)
  if (d.order == 0u) {
    o.w = i % d.w;
    i /= d.w;
    o.z = i % d.h;
    i /= d.h;
    o.y = i % d.c;
    o.x = i / d.c;
  } else {
    o.y = i % d.c;
    i /= d.c;
    o.w = i % d.w;
    i /= d.w;
    o.z = i % d.h;
    o.x = i / d.h;
  }
  return o;
}

// Linear index of a group of 256 invocations in a 2D grid (gl_NumWorkGroups.x groups per row), to go beyond
// the limit of 65535 groups on one axis.
uint linear_invocation() {
  return (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * 256u + gl_LocalInvocationIndex;
}

#ifdef KIRARI_NET_F16
// Saturated conversion to float16: beyond ±65,504, float16_t(v) gives ±Inf, which the following layers
// propagate as NaN; here the value is clamped to the largest finite float16. A NaN stays a NaN.
float16_t to_half(float v) { return float16_t(isnan(v) ? v : clamp(v, -65504.0, 65504.0)); }
// to_half per component, for wide writes (four or eight Nhwc16 channels at once): same clamp, same
// conversion, so the same bits.
f16vec4 to_half4(vec4 v) { return f16vec4(mix(clamp(v, vec4(-65504.0), vec4(65504.0)), v, isnan(v))); }
#define KIRARI_NET_BUFFER(b, name, access)                                       \
  layout(std430, binding = b) access buffer name##F { float v[]; } name##_f; \
  layout(std430, binding = b) access buffer name##H { float16_t v[]; } name##_h;
#define KIRARI_LOAD(name, type, i) ((type) == 1u ? float(name##_h.v[i]) : name##_f.v[i])
#define KIRARI_STORE(name, type, i, value) \
  if ((type) == 1u) {                   \
    name##_h.v[i] = to_half(value);      \
  } else {                              \
    name##_f.v[i] = (value);            \
  }
#else
#define KIRARI_NET_BUFFER(b, name, access) layout(std430, binding = b) access buffer name##F { float v[]; } name##_f;
#define KIRARI_LOAD(name, type, i) (name##_f.v[i])
#define KIRARI_STORE(name, type, i, value) name##_f.v[i] = (value);
#endif

#endif  // KIRARI_NET_TENSOR_GLSL
