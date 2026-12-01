#include <array>
#include <cassert>
#include <vector>

#include "cta_geometry.h"

using namespace span_cta;

void coverage(int width, int height, Rows rows) {
  const auto g = grid(width, rows);
  assert(g.x == (width + 31) / 32);
  assert(g.y == (rows.end - 1) / 4 - rows.begin / 4 + 1);
  const auto rev = [](int i, int n) { return static_cast<int>(reverse_axis(i, n)); };
  std::vector<int> stock(width * height), reversed(width * height);
  for (int physical = 0; physical < g.x * g.y; ++physical) {
    const int bx = physical % g.x, by = physical / g.x;
    assert(rev(rev(bx, g.x), g.x) == bx);
    assert(rev(rev(by, g.y), g.y) == by);
    assert(rev(by, g.y) * g.x + rev(bx, g.x) == g.x * g.y - 1 - physical);
    for (bool reverse : {false, true}) {
      const int x = 32 * (reverse ? rev(bx, g.x) : bx);
      const int y = aligned_first(rows.begin) + 4 * (reverse ? rev(by, g.y) : by);
      for (int yy = y; yy < y + 4; ++yy)
        for (int xx = x; xx < x + 32; ++xx)
          if (xx < width && yy >= rows.begin && yy < rows.end)
            ++(reverse ? reversed : stock).at(yy * width + xx);
    }
  }
  assert(reversed == stock);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      assert(reversed.at(y * width + x) == (rows.begin <= y && y < rows.end ? 1 : 0));
}

void waves(int height, int band, const std::vector<std::array<int, 4>>& expected) {
  int i = 0;
  for_each_wave(height, band, [&](Rows c1, Rows c2) {
    assert((std::array{c1.begin, c1.end, c2.begin, c2.end} == expected.at(i++)));
    for (int y = c2.begin; y < c2.end; ++y) {
      // Une paire F(2,3) valide lit les quatre lignes [pair-1, pair+2].
      const int last = (y / 2) * 2 + 2;
      assert(last >= height || last < c1.end);
    }
  });
  assert(i == static_cast<int>(expected.size()));
}

int main() {
  assert(aligned_first(7) == 4);
  for (int width : {1, 31, 32, 33, 35, 65})
    for (Rows rows : {Rows{0, 1}, Rows{0, 17}, Rows{7, 16}, Rows{11, 17}, Rows{16, 17}})
      coverage(width, 17, rows);
  coverage(960, 540, {124, 252});
  waves(17, 7, {{0, 6, 0, 4}, {6, 12, 4, 10}, {12, 17, 10, 17}});
  waves(540, 128, {{0, 126, 0, 124}, {126, 254, 124, 252}, {254, 382, 252, 380},
                    {382, 510, 380, 508}, {510, 540, 508, 540}});
  waves(3, 1, {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 3, 0, 3}});
}
