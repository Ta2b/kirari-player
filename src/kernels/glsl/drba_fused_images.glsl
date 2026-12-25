// The three images of a trio that the kernels of fused DistilDRBA sample, in the order of time, at the size of
// a block's input: their colours on ten bits, their encodings by four channels, in float16
// (drba_fused_reduce.comp, drba_fused_pack.comp). A point is given in texels, centres at .5; beyond the
// border, the border. KIRARI_SAMPLED_AT: the binding of the first.
#ifndef KIRARI_DRBA_FUSED_IMAGES_GLSL
#define KIRARI_DRBA_FUSED_IMAGES_GLSL

layout(binding = KIRARI_SAMPLED_AT) uniform sampler2D colors_0;
layout(binding = KIRARI_SAMPLED_AT + 1) uniform sampler2D encoding_0a;
layout(binding = KIRARI_SAMPLED_AT + 2) uniform sampler2D encoding_0b;
layout(binding = KIRARI_SAMPLED_AT + 3) uniform sampler2D encoding_0c;
layout(binding = KIRARI_SAMPLED_AT + 4) uniform sampler2D encoding_0d;
layout(binding = KIRARI_SAMPLED_AT + 5) uniform sampler2D colors_1;
layout(binding = KIRARI_SAMPLED_AT + 6) uniform sampler2D encoding_1a;
layout(binding = KIRARI_SAMPLED_AT + 7) uniform sampler2D encoding_1b;
layout(binding = KIRARI_SAMPLED_AT + 8) uniform sampler2D encoding_1c;
layout(binding = KIRARI_SAMPLED_AT + 9) uniform sampler2D encoding_1d;
layout(binding = KIRARI_SAMPLED_AT + 10) uniform sampler2D colors_2;
layout(binding = KIRARI_SAMPLED_AT + 11) uniform sampler2D encoding_2a;
layout(binding = KIRARI_SAMPLED_AT + 12) uniform sampler2D encoding_2b;
layout(binding = KIRARI_SAMPLED_AT + 13) uniform sampler2D encoding_2c;
layout(binding = KIRARI_SAMPLED_AT + 14) uniform sampler2D encoding_2d;

// n, the image: a constant, or the same for the whole dispatch (drba_side). q, a constant: channels 4q to
// 4q + 3.
vec3 color_at(uint n, vec2 at) {
  if (n == 0u) return textureLod(colors_0, at, 0.0).rgb;
  if (n == 1u) return textureLod(colors_1, at, 0.0).rgb;
  return textureLod(colors_2, at, 0.0).rgb;
}

vec4 encoding_at(uint n, uint q, vec2 at) {
  if (n == 0u) {
    if (q == 0u) return textureLod(encoding_0a, at, 0.0);
    if (q == 1u) return textureLod(encoding_0b, at, 0.0);
    if (q == 2u) return textureLod(encoding_0c, at, 0.0);
    return textureLod(encoding_0d, at, 0.0);
  }
  if (n == 1u) {
    if (q == 0u) return textureLod(encoding_1a, at, 0.0);
    if (q == 1u) return textureLod(encoding_1b, at, 0.0);
    if (q == 2u) return textureLod(encoding_1c, at, 0.0);
    return textureLod(encoding_1d, at, 0.0);
  }
  if (q == 0u) return textureLod(encoding_2a, at, 0.0);
  if (q == 1u) return textureLod(encoding_2b, at, 0.0);
  if (q == 2u) return textureLod(encoding_2c, at, 0.0);
  return textureLod(encoding_2d, at, 0.0);
}

#endif  // KIRARI_DRBA_FUSED_IMAGES_GLSL
