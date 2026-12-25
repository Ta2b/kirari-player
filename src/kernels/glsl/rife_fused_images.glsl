// The images that the glues of fused RIFE warp, as texels that rife_fused_pack.comp wrote once: the colours of
// A and of B on ten bits, their encodings in float16. KIRARI_IMAGES_AT: the binding of the first.
#ifndef KIRARI_RIFE_FUSED_IMAGES_GLSL
#define KIRARI_RIFE_FUSED_IMAGES_GLSL

layout(binding = KIRARI_IMAGES_AT) uniform sampler2D colors_a;
layout(binding = KIRARI_IMAGES_AT + 1) uniform sampler2D encoding_a;
layout(binding = KIRARI_IMAGES_AT + 2) uniform sampler2D colors_b;
layout(binding = KIRARI_IMAGES_AT + 3) uniform sampler2D encoding_b;

#endif  // KIRARI_RIFE_FUSED_IMAGES_GLSL
