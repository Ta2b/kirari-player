// The texels of an image that the first block of fused RIFE reads, side by side in images of their own: before any
// flow, it samples each square of 8 × 8 pixels where its four central ones meet. Read there, a card brings most of the
// image for a sixteenth of it. The first block samples these with the same weights, in the middle of squares of 2 × 2.
// KIRARI_FIRST_AT: the binding of the first of the two.
#ifndef KIRARI_RIFE_FUSED_FIRST_GLSL
#define KIRARI_RIFE_FUSED_FIRST_GLSL

layout(r32ui, binding = KIRARI_FIRST_AT) writeonly uniform uimage2D first_colours;  // read back as A2B10G10R10
layout(rgba16f, binding = KIRARI_FIRST_AT + 1) writeonly uniform image2D first_encoding;

bool in_first(ivec2 p) {
  const ivec2 q = p & 7;
  return (q.x == 3 || q.x == 4) && (q.y == 3 || q.y == 4);
}
ivec2 first_place(ivec2 p) { return (p >> 3) * 2 + (p & 7) - 3; }

#endif  // KIRARI_RIFE_FUSED_FIRST_GLSL
