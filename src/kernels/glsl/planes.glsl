// Direct read of a decoded image's planes: FFmpeg's multiplanar VkImage (NV12, P010, P016: luma in plane 0, interleaved
// CbCr in plane 1), viewed plane by plane as UNORM at the container's size (R8, R16: P010 too,
// gpu/vulkan/backend/io/image.cpp) and read without filtering by texelFetch. The container code comes back by
// multiplying by the plane's maximum; P010 thus keeps its 10 bits in the high bits (kernels/spec/color.h: shift = 6).
// Same results as yuv.glsl's reads in a tightly laid out buffer. Included after yuv.glsl; KIRARI_INTERLEAVED and
// KIRARI_SUBSAMPLED always hold here.
#ifndef KIRARI_PLANES_GLSL
#define KIRARI_PLANES_GLSL

float plane_max() {
  return KIRARI_SAMPLE_BYTES == 1u ? 255.0 : 65535.0;
}

// Container code of a UNORM value read from the plane: exact, rounding makes up for the hardware's float
// conversion.
uint plane_code(float unorm) {
  return uint(round(unorm * plane_max()));
}

// Luma (x, y) of plane 0.
uint luma_code(sampler2D luma, uint x, uint y) {
  return plane_code(texelFetch(luma, ivec2(int(x), int(y)), 0).r);
}

// Sample sample_x (chroma_sample_index: 2x for Cb, 2x + 1 for Cr) of row y of plane 1, whose every texel
// carries Cb then Cr.
uint chroma_code_at(sampler2D chroma, uint sample_x, uint y) {
  vec4 t = texelFetch(chroma, ivec2(int(sample_x >> 1u), int(y)), 0);
  return plane_code((sample_x & 1u) == 0u ? t.r : t.g);
}

#endif  // KIRARI_PLANES_GLSL
