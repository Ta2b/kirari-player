// Who computes which rows of SPAN on an RTX 20 (nets/span/shares.h), without CUDA: each row of each strip is
// computed once, inside the image, the tiles of a run are those its warps go through, and its rows taken one
// by one (place_of) are the same.
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/nvidia/nets/span/shares.h"

namespace kirari::gpu::cuda::span_lines {
namespace {

constexpr int kHigh = 3;  // rows of a tile (kRows, nets/span/turing_block.cuh)

struct Outcome {
  bool inside = true, once = true, counted = true, placed = true;
  int most = 0, near = 0;  // tiles of the longest run; per cent of the borders computed side by side
};

// The runs of every SM, row after row, as Walk goes through them (nets/span/turing_block.cuh).
Outcome play(const Shares& s) {
  Outcome out;
  std::vector<int> tile(static_cast<std::size_t>(s.strips) * static_cast<std::size_t>(s.rows), -1);
  const auto at = [&](int strip, int row) -> int& {
    return tile[static_cast<std::size_t>(strip) * static_cast<std::size_t>(s.rows) +
                static_cast<std::size_t>(row)];
  };
  for (int sm = 0; sm < s.sms; ++sm) {
    const Run run = run_of(s, sm);
    int strip = run.strip, first = run.first, left = run.left, tiles = 0;
    while (left > 0) {
      const int rows = std::min(left, s.rows - first);
      if (strip < 0 || strip >= s.strips || first < 0 || rows <= 0) return {.inside = false};
      for (int i = 0; i < rows; ++i) {
        const Place place = place_of(s, run, run.left - left + i);
        out.placed = out.placed && place.strip == strip && place.row == first + i;
        int& when = at(strip, first + i);
        out.once = out.once && when < 0;
        when = tiles + (i + 1) / kHigh;
      }
      // From the row above the piece to the one below it.
      for (int y = first - 1; y <= first + rows; y += kHigh) ++tiles;
      left -= rows;
      strip += s.step;
      first = s.top;
    }
    out.counted = out.counted && tiles == tiles_of(s, run, kHigh);
    out.most = std::max(out.most, tiles);
  }
  out.once = out.once && std::ranges::none_of(tile, [](int when) { return when < 0; });
  if (!out.once || s.strips < 2) return out;
  int near = 0;
  for (int strip = 0; strip + 1 < s.strips; ++strip)
    for (int row = 0; row < s.rows; ++row) near += std::abs(at(strip, row) - at(strip + 1, row)) < 3 ? 1 : 0;
  out.near = 100 * near / ((s.strips - 1) * s.rows);
  return out;
}

TEST_CASE("SPAN on an RTX 20: each row is computed once", "[gpu][span]") {
  for (int sms = 1; sms <= 80; ++sms)
    for (int strips = 1; strips <= 61; strips += strips < 32 ? 1 : 7)
      for (const int rows : {1, 2, 3, 7, 50, 135, 540}) {
        for (const Shares& s :
             {share_out(strips, rows, sms, kHigh), Shares{.strips = strips, .rows = rows, .sms = sms}}) {
          const Outcome out = play(s);
          if (out.inside && out.once && out.counted && out.placed) continue;
          CAPTURE(sms, strips, rows, s.parts, s.top, s.step, out.inside, out.once, out.counted, out.placed);
          FAIL("a row is missing, computed twice, not counted or not where place_of has it");
        }
      }
}

// At 1080p on the 40 SMs of a T4: the borders are shared, for one tile more than one strip after the other.
TEST_CASE("SPAN on an RTX 20: neighbouring strips go down side by side", "[gpu][span]") {
  const Outcome after = play({.strips = 30, .rows = 540, .sms = 40});
  const Outcome side = play(share_out(30, 540, 40, kHigh));
  CHECK(after.most == 137);
  CHECK(after.near == 0);
  CHECK(side.most == 138);
  CHECK(side.near >= 97);
}

}  // namespace
}  // namespace kirari::gpu::cuda::span_lines
