// The window attention of GMFlow's transformer (arXiv 2111.13680) cut for the kernels of both backends.
//
// A token attends to those of its window; in the shifted layers, to those of its window that were beside it
// before the shift. Each of these parts is a rectangle of the image and an attention of its own, a region, so
// that nothing is masked. The kernels that compare tokens by tiles of 32 lay those of a region side by side,
// padded to whole tiles.
//
// tests/unit/gpu/gmflow_windows_test.cpp compares the regions with GMFlow's mask.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace kirari::kernels::gmflow {

inline constexpr int kTile = 32;

// A region in the image, in tokens.
struct Part {
  int top = 0, left = 0;
  int rows = 0, columns = 0;
  constexpr int tokens() const { return rows * columns; }
};

// The extents of the regions along an axis, before the shift: the windows, and the last one cut where the
// image was joined to its other end.
inline std::vector<std::array<int, 2>> extents(int length, int splits, int shift) {
  const int window = length / splits;
  std::vector<std::array<int, 2>> parts;
  for (int i = 0; i + 1 < splits; ++i) parts.push_back({i * window, (i + 1) * window});
  parts.push_back({length - window, length - shift});
  if (shift > 0) parts.push_back({length - shift, length});
  return parts;
}

// The regions of height × width tokens, splits × splits windows, shifted by half a window or not: row of
// windows after row of windows.
inline std::vector<Part> parts(int height, int width, int splits, bool shifted) {
  const int down = shifted ? height / splits / 2 : 0, right = shifted ? width / splits / 2 : 0;
  std::vector<Part> out;
  for (const auto& [top, bottom] : extents(height, splits, down))
    for (const auto& [left, end] : extents(width, splits, right))
      out.push_back({.top = (top + down) % height,
                     .left = (left + right) % width,
                     .rows = bottom - top,
                     .columns = end - left});
  return out;
}

struct Region {
  int first = 0;  // its first tile
  int tokens = 0;
  constexpr int tiles() const { return (tokens + kTile - 1) / kTile; }
};

// The tokens of an image in the order of their regions, longest first. order: for each place of a tile, the
// token, row by row in the image; in the padding, the complement of the last token of the region.
struct Cut {
  std::vector<int> order;
  std::vector<Region> regions;
  int tiles() const { return static_cast<int>(order.size()) / kTile; }
};

inline Cut cut(int height, int width, int splits, bool shifted) {
  std::vector<Part> all = parts(height, width, splits, shifted);
  std::ranges::stable_sort(all, [](const Part& a, const Part& b) { return a.tokens() > b.tokens(); });
  Cut out;
  for (const Part& part : all) {
    const Region& region = out.regions.emplace_back(Region{.first = out.tiles(), .tokens = part.tokens()});
    for (int y = part.top; y < part.top + part.rows; ++y)
      for (int x = part.left; x < part.left + part.columns; ++x) out.order.push_back(y * width + x);
    out.order.resize(static_cast<std::size_t>(region.first + region.tiles()) * kTile, ~out.order.back());
  }
  return out;
}

}  // namespace kirari::kernels::gmflow
