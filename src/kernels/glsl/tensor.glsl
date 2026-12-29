// Element of the networks' planar RGB tensors (NCHW without batch): float, or float16_t when the shader is
// compiled with KIRARI_TENSOR_F16 (the "_f16" variant, 16-bit storage, computation in float). The
// intermediate buffers of the separable passes stay in float in both variants. Included first, before any
// declaration: it enables an extension. KIRARI_TENSOR4: four elements in a row, read or written together.
#ifndef KIRARI_TENSOR_GLSL
#define KIRARI_TENSOR_GLSL

#ifdef KIRARI_TENSOR_F16
#extension GL_EXT_shader_16bit_storage : require
#define KIRARI_TENSOR float16_t
#define KIRARI_TENSOR4 f16vec4
#else
#define KIRARI_TENSOR float
#define KIRARI_TENSOR4 vec4
#endif

#endif  // KIRARI_TENSOR_GLSL
