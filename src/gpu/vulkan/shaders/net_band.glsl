// The rows of its output that a dispatch computes, and where its tensors keep theirs (net/waves.h): row y at (y +
// place) modulo rows. A tensor stored whole has as many rows as the image, and place 0.
#ifndef KIRARI_NET_BAND_GLSL
#define KIRARI_NET_BAND_GLSL

layout(push_constant) uniform Band {
  uint from, to;
  uint src_rows, src_place;              // the input
  uint res_rows, res_place;              // the residual
  uint dst_rows, dst_place;              // the output
  uint src_pixel, res_pixel, dst_pixel;  // 32-bit words from a pixel to the next
  uint zero;                             // 0, which the compiler does not know
} band;

// The place of a row a little after another one, from the place of that one: at most one turn of the ring.
uint band_place(uint place, uint rows) { return min(place, place - rows); }

#endif
