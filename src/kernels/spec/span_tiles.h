// Contract of SPAN's tiles ("moving tiles"): only the tiles that changed go through SPAN again, the rest of
// the output reuses that of the previous image.
//
// Grid. The engine gives it (gpu::Engine::span_tile_grid) in the pixels of its input (the working image):
// tile_w × tile_h, from (0, 0), row by row, last row and column truncated. It is the tile of its kernels, so
// that a tile is computed or skipped as a whole block.
//
// Halo. An output depends on the input up to the network's reach (its receptive field): the sum of the radii
// of its convolutions along the longest path, computed by the engine on its layers (SPAN 2×: conv_1, three
// 3×3 per block and to_pixel, i.e. 3 · blocks + 2 half-resolution pixels), rounded to tiles (reach_cols,
// reach_rows).
//
// Why it is exact. The engine computes ALL its layers on the same region R: the tiles to recompute (the core
// C) dilated by the halo. Outside R, its intermediate buffers hold anything (another image, another engine of
// the lane); a wrong value only propagates by one radius per layer, hence by at most the reach at the output.
// Any output farther than the reach from R's edge only sees correct values: this is the case for all of C.
// The output of C is written; the rest of the output is not touched. The image's edges keep their zero
// padding (the kernels apply it outside the image, not outside R).
//
// Shift. On a pan by a whole step (2 working pixels for unshuffling, 4 in height with Winograd by pairs of
// rows), without zoom or rotation, the previous output is shifted by (dx, dy) · scale output pixels, before
// the computation: only the band that enters the image (and the drawings that move over the background) needs
// recomputing. The shift only reads the previous image: a pixel whose source leaves the image is not written
// (its tile is in C).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace kirari::kernels {

// At most this many tiles (128 32-bit words per mask): beyond, the engine computes the whole image.
inline constexpr int kSpanTileMaxCount = 4096;
inline constexpr int kSpanTileMaskWords = kSpanTileMaxCount / 32;

struct SpanTileGrid {
  int tile_w = 0;  // pixels of the engine's input; 0: the engine does not compute by tiles
  int tile_h = 0;
  int cols = 0;
  int rows = 0;
  int reach_cols = 0;  // halo, en tuiles
  int reach_rows = 0;
  int shift_step = 0;    // step of a whole shift, input pixels
  int scale = 0;         // output pixels per input pixel
  int shift_step_y = 0;  // distinct vertical step if nonzero, otherwise shift_step

  constexpr bool usable() const {
    return tile_w > 0 && tile_h > 0 && cols > 0 && rows > 0 && cols * rows <= kSpanTileMaxCount &&
           shift_step > 0 && scale > 0 && shift_step_y >= 0;
  }
  constexpr int count() const { return cols * rows; }
  constexpr bool accepts_shift(int x, int y) const {
    const int step_y = shift_step_y != 0 ? shift_step_y : shift_step;
    return usable() && x % shift_step == 0 && y % step_y == 0;
  }
};

constexpr int span_tiles_along(int side, int tile) {
  return tile > 0 ? (side + tile - 1) / tile : 0;
}

// The reach (pixels) in tiles of side tile, rounded up.
constexpr int span_reach_tiles(int reach_px, int tile) {
  return tile > 0 ? (reach_px + tile - 1) / tile : 0;
}

// A row of at most 64 tiles fits in a word. Propagating left and right by reaches 1, 2, 4, etc. avoids
// rewriting the overlapping halos.
inline std::vector<std::uint8_t> dilate_span_tile_rows(std::span<const std::uint8_t> core, int cols, int rows,
                                                       int reach_cols, int reach_rows) {
  const auto stride = static_cast<std::size_t>(cols);
  std::vector<std::uint64_t> wide(static_cast<std::size_t>(rows));
  for (int row = 0; row < rows; ++row) {
    const auto index = static_cast<std::size_t>(row) * stride;
    std::uint64_t bits = 0;
    for (std::size_t col = stride; col > 0; --col)
      bits = (bits << 1) | static_cast<std::uint64_t>(core[index + col - 1] != 0);
    int remaining = std::min(reach_cols, cols - 1);
    for (int step = 1; remaining > 0; step *= 2) {
      const int offset = std::min(remaining, step);
      bits |= (bits << offset) | (bits >> offset);
      remaining -= offset;
    }
    wide[static_cast<std::size_t>(row)] = bits;
  }

  std::vector<std::uint8_t> out(core.size(), 0);
  const int reach = std::min(reach_rows, rows - 1);
  for (int row = 0; row < rows; ++row) {
    const int first = std::max(0, row - reach), last = std::min(rows - 1, row + reach);
    std::uint64_t bits = 0;
    for (int y = first; y <= last; ++y) bits |= wide[static_cast<std::size_t>(y)];
    const auto index = static_cast<std::size_t>(row) * stride;
    for (std::size_t col = 0; col < stride; ++col)
      out[index + col] = static_cast<std::uint8_t>((bits >> col) & 1U);
  }
  return out;
}

// The core dilated by a rectangle of reach_cols × reach_rows tiles on each side (separable: rows then
// columns). core: cols × rows bytes, nonzero = tile to recompute.
inline std::vector<std::uint8_t> dilate_span_tiles(std::span<const std::uint8_t> core, int cols, int rows,
                                                   int reach_cols, int reach_rows) {
  if (cols > 0 && cols <= 64 && rows > 0 && reach_cols >= 0 && reach_rows >= 0)
    return dilate_span_tile_rows(core, cols, rows, reach_cols, reach_rows);
  const auto at = [cols](int c, int r) {
    return static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c);
  };
  std::vector<std::uint8_t> wide(core.size(), 0);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      if (core[at(c, r)] == 0) continue;
      const int c0 = std::max(0, c - reach_cols), c1 = std::min(cols - 1, c + reach_cols);
      for (int x = c0; x <= c1; ++x) wide[at(x, r)] = 1;
    }
  }
  std::vector<std::uint8_t> out(core.size(), 0);
  for (int c = 0; c < cols; ++c) {
    for (int r = 0; r < rows; ++r) {
      if (wide[at(c, r)] == 0) continue;
      const int r0 = std::max(0, r - reach_rows), r1 = std::min(rows - 1, r + reach_rows);
      for (int y = r0; y <= r1; ++y) out[at(c, y)] = 1;
    }
  }
  return out;
}

// The bit mask for the kernels: tile t (row by row) at bit t % 32 of word t / 32. words must hold
// kSpanTileMaskWords words; a tile beyond kSpanTileMaxCount is not written.
inline void pack_span_tiles(std::span<const std::uint8_t> tiles, std::span<std::uint32_t> words) {
  std::ranges::fill(words, 0U);
  const std::size_t count = std::min(tiles.size(), words.size() * 32U);
  for (std::size_t t = 0; t < count; ++t)
    if (tiles[t] != 0) words[t / 32U] |= 1U << (t % 32U);
}

// The number of nonzero tiles.
inline int count_span_tiles(std::span<const std::uint8_t> tiles) {
  return static_cast<int>(std::ranges::count_if(tiles, [](std::uint8_t v) { return v != 0; }));
}

}  // namespace kirari::kernels
