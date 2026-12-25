// The rows of its output that a dispatch computes, and where its tensors keep theirs (net/waves.h): row y at (y +
// place) modulo rows. A tensor stored whole has as many rows as the image, and place 0.
#ifndef KIRARI_NET_BAND_GLSL
#define KIRARI_NET_BAND_GLSL

struct Rows { uint rows, place, pixel; };  // pixel: 32-bit words from a pixel to the next
layout(push_constant) uniform Band {
#ifdef BAND_ADDRESSES  // of the buffers of the dispatch, where its shader reaches them so
  BAND_ADDRESSES
#endif
  uint from, to;
  uint zero;  // 0, which the compiler does not know
  Rows dst;
  Rows src[3];
} band;

// The place of a row a little after another one, from the place of that one: at most one turn of the ring.
uint band_place(uint place, uint rows) { return min(place, place - rows); }
// The place of a row.
uint band_row(uint row, Rows tensor) { return (row + tensor.place) % tensor.rows; }

#endif
