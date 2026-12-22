// The bilinear blend of four neighbours (kernels/spec/warp.h): along x, then along y, each product and sum
// rounded like the CPU reference ("precise": the driver contracts nothing into FMA). Shared by the warp, the
// glue of fused RIFE and DistilDRBA, and fused TemporalFix: a driver gives them all the same last bit.
#ifndef KIRARI_BILINEAR_GLSL
#define KIRARI_BILINEAR_GLSL

// p00 and p10 on the first row, p01 and p11 on the second; fx and fy, the fractions of the point.
float bilinear_blend(float p00, float p10, float p01, float p11, float fx, float fy) {
  precise float top = p00 * (1.0 - fx) + p10 * fx;
  precise float bottom = p01 * (1.0 - fx) + p11 * fx;
  precise float value = top * (1.0 - fy) + bottom * fy;
  return value;
}

#endif  // KIRARI_BILINEAR_GLSL
