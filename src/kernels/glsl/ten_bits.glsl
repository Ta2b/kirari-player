// Three colours from 0 to 1 as a texel of ten bits each, that a kernel writes as R32_UINT and that the texture
// units read as A2B10G10R10 (gpu/vulkan/compute/image.h). With its alpha at one, a fetch among zeros gives the
// share of the image in its four texels.
#ifndef KIRARI_TEN_BITS_GLSL
#define KIRARI_TEN_BITS_GLSL

uint ten_bits(vec3 colour) {
  const uvec3 code = uvec3(roundEven(clamp(colour, 0.0, 1.0) * 1023.0));
  return code.r | (code.g << 10u) | (code.b << 20u) | (3u << 30u);
}

#endif  // KIRARI_TEN_BITS_GLSL
