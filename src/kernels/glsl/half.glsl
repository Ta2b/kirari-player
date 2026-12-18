// The float16 rounding of the Vulkan kernels, written in float: unpackHalf2x16(packHalf2x16(v)) folds into v
// with some compilers (llvmpipe: 60 cases out of 60), and the kernel would then no longer do the rounding
// that the CPU reference and the CUDA kernel do.
#ifndef KIRARI_HALF_GLSL
#define KIRARI_HALF_GLSL

// v rounded to the nearest float16, ties to even: the value a float16_t write keeps. Multiplying by a power
// of two is exact; below 2^-14, the subnormal step (2^-24). The two powers, 2^(10 - e) and its inverse, are
// written by their bits, without ldexp or division: same values. Beyond 65504, infinity or NaN: returned as
// is.
float half_rounded(float v) {
  float a = abs(v);
  if (!(a < 65504.0)) return v;
  int e = max((floatBitsToInt(a) >> 23) - 127, -14);
  return roundEven(v * intBitsToFloat((137 - e) << 23)) * intBitsToFloat((117 + e) << 23);
}

#endif
