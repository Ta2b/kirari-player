// The way of a group of net_conv_relay.comp through the tiles of a dispatch, 16 × 4 pixels each, down one column of
// tiles after the other: the tiles of a column share two rows of pixels, two columns share two columns of pixels.
//
// The groups have equal shares. On an RTX 20 (KIRARI_MATRIX_EIGHT), whose cache holds a few rows of an image, they go
// down neighbouring columns side by side, so that the pixels that two columns share are still in the cache: 2 % less
// time for SPAN on a T4 at 1080p. Elsewhere, the shares follow each other in the order of the tiles.
#ifndef KIRARI_NET_RELAY_TILES_GLSL
#define KIRARI_NET_RELAY_TILES_GLSL

struct Tile { uint x, y; };  // its first column; its first row, from the first of the dispatch

const uint TX = (W + 15u) / 16u;  // columns of tiles
#ifdef KIRARI_MATRIX_EIGHT
const uint WHOLE = TX / GROUPS;           // columns that a group takes whole, GROUPS apart
#else
const uint WHOLE = 0u;
#endif
const uint OTHERS = TX - WHOLE * GROUPS;  // those that the groups share
const uint EACH_OTHER = OTHERS == 0u ? 1u : OTHERS;
const bool EVEN = WHOLE > 0u && OTHERS > 0u && GROUPS % EACH_OTHER == 0u;  // as many groups in each of these
Tile others;                              // the first one of the group in them

uint tiles_down() { return (band.to - band.from + 3u) / 4u; }

Tile tile_after(const Tile t) {
  if (t.y + 4u < band.to - band.from) return Tile(t.x, t.y + 4u);
  if (t.x / 16u >= WHOLE * GROUPS) return Tile(t.x + 16u, 0u);
  return t.x / 16u + GROUPS < WHOLE * GROUPS ? Tile(t.x + 16u * GROUPS, 0u) : others;
}
Tile first_tile(out uint tiles) {
  const uint down = tiles_down(), group = gl_WorkGroupID.x;
  uint first = group * (OTHERS * down) / GROUPS, last = (group + 1u) * (OTHERS * down) / GROUPS;
  if (EVEN) {
    const uint parts = GROUPS / EACH_OTHER, part = group / EACH_OTHER;
    const uint column = group % EACH_OTHER * down;
    first = column + part * down / parts;
    last = column + (part + 1u) * down / parts;
  }
  tiles = WHOLE * down + last - first;
  others = Tile((WHOLE * GROUPS + first / max(down, 1u)) * 16u, first % max(down, 1u) * 4u);
  return WHOLE > 0u ? Tile(group * 16u, 0u) : others;
}

#endif
