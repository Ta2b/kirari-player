// YUV formats of the kernels: specialization constants, choice of spec.h constants and access to codes stored
// in 32-bit words. A plane starts at a byte offset that is a multiple of 4 in the bound view, and so does its
// row stride: a 16-bit sample never straddles two words. The numbers follow kernels::Format, Matrix and Range
// (gpu/vulkan/compute/kernel_types.h). Included after kirari_kernels_spec.glsl and common.glsl.
#ifndef KIRARI_YUV_GLSL
#define KIRARI_YUV_GLSL

const uint KIRARI_FORMAT_NV12 = 0u;
const uint KIRARI_FORMAT_P010 = 1u;
const uint KIRARI_FORMAT_P016 = 2u;
const uint KIRARI_FORMAT_YUV420P = 3u;
const uint KIRARI_FORMAT_YUV420P10 = 4u;
const uint KIRARI_FORMAT_YUV444P16 = 5u;

const uint KIRARI_MATRIX_BT601 = 0u;
const uint KIRARI_MATRIX_BT709 = 1u;
const uint KIRARI_MATRIX_BT2020 = 2u;

// Set by the host from kernels::info(format): nothing of the structure is copied here.
layout(constant_id = 0) const uint KIRARI_FORMAT = KIRARI_FORMAT_NV12;
layout(constant_id = 1) const uint KIRARI_MATRIX = KIRARI_MATRIX_BT709;
layout(constant_id = 2) const uint KIRARI_RANGE = 0u;  // 0 limited, 1 full
layout(constant_id = 3) const uint KIRARI_SAMPLE_BYTES = 1u;
layout(constant_id = 4) const bool KIRARI_INTERLEAVED = true;
layout(constant_id = 5) const bool KIRARI_SUBSAMPLED = true;

const uint KIRARI_SAMPLES_PER_WORD = 4u / KIRARI_SAMPLE_BYTES;

// yuv_scale(format, plage) : (yoff, yscale, coff, cscale).
vec4 yuv_scale() {
  bool full = KIRARI_RANGE == 1u;
  if (KIRARI_FORMAT == KIRARI_FORMAT_NV12) return full ? KIRARI_YUV_SCALE_NV12_FULL : KIRARI_YUV_SCALE_NV12_LIMITED;
  if (KIRARI_FORMAT == KIRARI_FORMAT_P010) return full ? KIRARI_YUV_SCALE_P010_FULL : KIRARI_YUV_SCALE_P010_LIMITED;
  if (KIRARI_FORMAT == KIRARI_FORMAT_P016) return full ? KIRARI_YUV_SCALE_P016_FULL : KIRARI_YUV_SCALE_P016_LIMITED;
  if (KIRARI_FORMAT == KIRARI_FORMAT_YUV420P) {
    return full ? KIRARI_YUV_SCALE_YUV420P_FULL : KIRARI_YUV_SCALE_YUV420P_LIMITED;
  }
  if (KIRARI_FORMAT == KIRARI_FORMAT_YUV420P10) {
    return full ? KIRARI_YUV_SCALE_YUV420P10_FULL : KIRARI_YUV_SCALE_YUV420P10_LIMITED;
  }
  return full ? KIRARI_YUV_SCALE_YUV444P16_FULL : KIRARI_YUV_SCALE_YUV444P16_LIMITED;
}

// quantizer(format) : (qdiv, qmax).
vec2 quantizer() {
  if (KIRARI_FORMAT == KIRARI_FORMAT_NV12) return KIRARI_QUANT_NV12;
  if (KIRARI_FORMAT == KIRARI_FORMAT_P010) return KIRARI_QUANT_P010;
  if (KIRARI_FORMAT == KIRARI_FORMAT_P016) return KIRARI_QUANT_P016;
  if (KIRARI_FORMAT == KIRARI_FORMAT_YUV420P) return KIRARI_QUANT_YUV420P;
  if (KIRARI_FORMAT == KIRARI_FORMAT_YUV420P10) return KIRARI_QUANT_YUV420P10;
  return KIRARI_QUANT_YUV444P16;
}

// coefficients(matrice) : (kr, kb).
vec2 coefficients() {
  if (KIRARI_MATRIX == KIRARI_MATRIX_BT601) return vec2(KIRARI_KR_BT601, KIRARI_KB_BT601);
  if (KIRARI_MATRIX == KIRARI_MATRIX_BT709) return vec2(KIRARI_KR_BT709, KIRARI_KB_BT709);
  return vec2(KIRARI_KR_BT2020, KIRARI_KB_BT2020);
}

// Byte of sample i of row y of a plane, from the start of the view.
uint sample_byte(uint offset, uint pitch, uint i, uint y) {
  return offset + y * pitch + i * KIRARI_SAMPLE_BYTES;
}

// The code stored at byte offset byte, extracted from the word that holds it.
uint sample_in_word(uint word, uint byte) {
  uint mask = KIRARI_SAMPLE_BYTES == 1u ? 0xFFu : 0xFFFFu;
  return (word >> ((byte & 3u) * 8u)) & mask;
}

// Places the code of sample s (0 first) in a word.
uint sample_to_word(uint code, uint s) {
  return code << (s * 8u * KIRARI_SAMPLE_BYTES);
}

// Cb (or Cr) sample of column x in an interleaved or planar plane.
uint chroma_sample_index(uint x, bool cr) {
  return KIRARI_INTERLEAVED ? 2u * x + (cr ? 1u : 0u) : x;
}

// normalize then to_rgb (spec/color.h, k_pre_combine), y, u and v in container codes.
vec3 yuv_to_rgb(float y, float u, float v) {
  vec4 s = yuv_scale();
  vec2 k = coefficients();
  precise float luma = (y - s.x) / s.y;
  precise float cb = (u - s.z) / s.w;
  precise float cr = (v - s.z) / s.w;
  precise float kg = 1.0 - k.x - k.y;
  precise float r = luma + 2.0 * (1.0 - k.x) * cr;
  precise float g = luma - (2.0 * k.y * (1.0 - k.y) * cb + 2.0 * k.x * (1.0 - k.x) * cr) / kg;
  precise float b = luma + 2.0 * (1.0 - k.y) * cb;
  return vec3(r, g, b);
}

// to_yuv (spec/color.h, k_post_matrix): normalized Y, Cb and Cr.
vec3 rgb_to_yuv(vec3 p) {
  vec2 k = coefficients();
  precise float luma = k.x * p.r + (1.0 - k.x - k.y) * p.g + k.y * p.b;
  precise float cb = (p.b - luma) / (2.0 * (1.0 - k.y));
  precise float cr = (p.r - luma) / (2.0 * (1.0 - k.x));
  return vec3(luma, cb, cr);
}

// encode_luma and encode_chroma (spec/color.h).
uint encode_luma(float luma) {
  vec4 s = yuv_scale();
  precise float raw = luma * s.y + s.x;
  return quantize(raw, quantizer());
}

uint encode_chroma(float c) {
  vec4 s = yuv_scale();
  precise float raw = c * s.w + s.z;
  return quantize(raw, quantizer());
}

#endif  // KIRARI_YUV_GLSL
