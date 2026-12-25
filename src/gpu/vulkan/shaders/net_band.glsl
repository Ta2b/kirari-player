// The rows of its output that a dispatch computes, and where its tensors keep theirs (net/waves.h): row y at (y +
// place) modulo rows. A tensor stored whole has as many rows as the image, and place 0.
#ifndef KIRARI_NET_BAND_GLSL
#define KIRARI_NET_BAND_GLSL

// row, pixel: 32-bit words from a row to the next, from a pixel to the next; first: those before the first value.
struct Rows { uint rows, place, row, pixel, first; };
layout(push_constant) uniform Band {
  uint from, to;
  uint zero;                 // 0, which the compiler does not know
  uint width, height;        // of the image
  uint in_slope, out_slope;  // of a LeakyRelu of the inputs, of the outputs (leaky), twice in float16
  uint scale;                // of what is added to the outputs, likewise
  // The slices of the outputs that the groups share: so many, and so many one after the other in a pixel; the next
  // ones go to the pixel on its right, then to the two below (DepthToSpace).
  uint slices, side_by_side;
  Rows dst;
  Rows src[3];
} band;

// The place of a row a little after another one, from the place of that one: at most one turn of the ring.
uint band_place(uint place, uint rows) { return min(place, place - rows); }
// The place of a row.
uint band_row(uint row, Rows tensor) { return (row + tensor.place) % tensor.rows; }

#endif
