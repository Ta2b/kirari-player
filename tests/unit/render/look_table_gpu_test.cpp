// The single-table look (render/look_table.h) against the stack walked LUT by LUT, on the GPU.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "grade_chain_support.h"
#include "render/grade_params.h"

namespace {

using namespace kirari::render;
using namespace kirari::render::gpu_test;

// The color set of the measurement: an SDR BT.709 image (grid of 48³ codes, gamma 2.4) lifted to 233 nits of
// white and put into PQ BT.2020, here as images of kSide² pixels, the last one completed with its last color.
constexpr int kSteps = 48;
constexpr std::size_t kColors = static_cast<std::size_t>(kSteps) * kSteps * kSteps;
constexpr std::size_t kPixels = static_cast<std::size_t>(kSide) * kSide;

std::vector<std::uint16_t> colour_set(std::size_t first) {
  std::vector<std::uint16_t> px(kPixels * 4);
  for (std::size_t i = 0; i < kPixels; ++i) {
    const std::size_t n = std::min(first + i, kColors - 1);
    const std::array<std::size_t, 3> rgb{n % kSteps, (n / kSteps) % kSteps, n / (kSteps * kSteps)};
    std::array<double, 3> lin{};
    for (std::size_t c = 0; c < 3; ++c)
      lin[c] = std::pow((static_cast<double>(rgb[c]) + 0.5) / kSteps, 2.4) * 203.0 * kAnimeLift;
    const std::array<double, 3> pq{
        nits_to_pq((0.6274040 * lin[0]) + (0.3292820 * lin[1]) + (0.0433136 * lin[2])),
        nits_to_pq((0.0690970 * lin[0]) + (0.9195400 * lin[1]) + (0.0113612 * lin[2])),
        nits_to_pq((0.0163916 * lin[0]) + (0.0880132 * lin[1]) + (0.8955950 * lin[2]))};
    for (std::size_t c = 0; c < 3; ++c)
      px[4 * i + c] = static_cast<std::uint16_t>(std::lround(pq[c] * 65535.0));
    px[4 * i + 3] = 65535;
  }
  return px;
}

struct Gaps {
  double max = 0.0;
  double p999 = 0.0;
  double p99 = 0.0;
  double mean = 0.0;
  std::size_t over_one = 0;  // colors off by more than one code
};

// The gap, in 10-bit PQ codes, from the table look to the exact look over the whole set (the largest of the
// three channels per color).
Gaps table_gaps(Gpu& gpu, GradeParams params, bool look_only) {
  std::vector<double> gaps;
  for (std::size_t first = 0; first < kColors; first += kPixels) {
    const std::vector<std::uint16_t> source = colour_set(first);
    params.look_table = 0.0;
    const std::vector<std::uint16_t> exact = graded_image(gpu, source, params, look_only);
    params.look_table = 1.0;
    const std::vector<std::uint16_t> table = graded_image(gpu, source, params, look_only);
    REQUIRE(gpu.grade->look_table_active());
    for (std::size_t i = 0; i < kPixels && first + i < kColors; ++i) {
      double gap = 0.0;
      for (std::size_t c = 0; c < 3; ++c)
        gap = std::max(gap, 1023.0 / 65535.0 * std::abs(double(exact[4 * i + c]) - double(table[4 * i + c])));
      gaps.push_back(gap);
    }
  }
  std::ranges::sort(gaps);
  Gaps out;
  out.max = gaps.back();
  out.p999 = gaps[gaps.size() * 999 / 1000];
  out.p99 = gaps[gaps.size() * 99 / 100];
  for (const double gap : gaps) out.mean += gap / static_cast<double>(gaps.size());
  out.over_one = static_cast<std::size_t>(std::ranges::count_if(gaps, [](double g) { return g > 1.0; }));
  return out;
}

void print(const char* what, const Gaps& g) {
  std::printf(
      "%s: maximal deviation %.2f 10-bit PQ codes, 99.9%% under %.2f, 99%% under %.2f, mean %.3f; "
      "%zu colors out of %zu more than one code off\n",
      what, g.max, g.p999, g.p99, g.mean, g.over_one, kColors);
}

TEST_CASE("table look: the shipped stack at 129 points, against the stack LUT by LUT",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile pile(0, 0, true);  // the player's 19 slots
  REQUIRE(gpu.grade->set_looks(pile.luts));
  GradeParams params = player_params(1000.0);
  params.look_mixes = pile.mixes;
  params.look_clean = 0.0;  // the look of a single pixel: the table and the stack read the same color
  const Gaps look = table_gaps(gpu, params, true);
  print("look alone (softened toe included)", look);
  // The bounds hold the approximation (docs/anime-hdr.md). The mean gap depends on the GPU: below 0.5 code on
  // lavapipe, 0.524 on an RTX 4070 Ti (driver 620, maximum 7.1 and 99.9% below 4 codes); the bound leaves
  // room for this rounding gap between devices, well below one code.
  CHECK(look.max < 10.0);
  CHECK(look.mean < 0.6);
  // One table for all these images: built once.
  CHECK(gpu.grade->look_table_builds() == 1);
}

TEST_CASE("table look: rebuilt when the intensity changes, without reading the hook again",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile pile(0, 0, true);
  REQUIRE(gpu.grade->set_looks(pile.luts));
  GradeParams params = player_params(1000.0);
  params.look_mixes = pile.mixes;
  params.look_clean = 0.0;
  params.look_table = 1.0;
  const std::vector<std::uint16_t> source = colour_set(40000);
  const std::vector<std::uint16_t> first = graded_image(gpu, source, params, true);
  CHECK(gpu.grade->look_table_builds() == 1);
  // The last pass's surface white does not touch the stack: the table stays.
  params.white_level = 0.8;
  (void)graded_image(gpu, source, params, true);
  CHECK(gpu.grade->look_table_builds() == 1);
  // Contrast at mid-travel: the table is redone, and follows the exact stack.
  params.look_mixes[12] = 0.5;
  const std::vector<std::uint16_t> table = graded_image(gpu, source, params, true);
  CHECK(gpu.grade->look_table_builds() == 2);
  CHECK(table != first);
  params.look_table = 0.0;
  const std::vector<std::uint16_t> exact = graded_image(gpu, source, params, true);
  CHECK_FALSE(gpu.grade->look_table_active());
  double sum = 0.0;
  for (std::size_t i = 0; i < exact.size(); i += 4)
    for (std::size_t c = 0; c < 3; ++c) sum += std::abs(double(exact[i + c]) - double(table[i + c]));
  CHECK(sum / static_cast<double>(kPixels * 3) * 1023.0 / 65535.0 < 0.5);
}

TEST_CASE("table look: none for an SDR output, which cuts the stack", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile pile(0, 0, true);
  REQUIRE(gpu.grade->set_looks(pile.luts));
  GradeParams hdr = player_params(1000.0);
  hdr.look_mixes = pile.mixes;
  hdr.look_table = 1.0;
  GradeParams sdr = hdr;
  sdr_tonemap(sdr);
  gpu.grade->set_params(sdr);
  CHECK_FALSE(gpu.grade->look_active());
  CHECK_FALSE(gpu.grade->look_table_active());  // 34 MB of video memory for nothing
  // HDR turned on during the video: the table comes with the stack.
  (void)graded_image(gpu, colour_set(0), hdr);
  CHECK(gpu.grade->look_active());
  CHECK(gpu.grade->look_table_active());
  CHECK(gpu.grade->look_table_builds() == 1);
}

TEST_CASE("table look: off, the exact hook to the bit", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile pile(0, 0, true);
  REQUIRE(gpu.grade->set_looks(pile.luts));
  GradeParams params = player_params(1000.0);
  params.look_mixes = pile.mixes;
  const std::vector<std::uint16_t> source = colour_set(0);
  const std::vector<std::uint16_t> before = graded_image(gpu, source, params);
  params.look_table = 1.0;
  (void)graded_image(gpu, source, params);
  params.look_table = 0.0;
  CHECK(graded_image(gpu, source, params) == before);
  CHECK_FALSE(gpu.grade->look_table_active());
}

// The player's whole chain (anime pass, look with the look_clean neighborhood, last pass): the gap the eye
// would see, to measure without a bound.
TEST_CASE("measure: the whole chain with the table look", "[.measure]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile pile(0, 0, true);
  set_player_output(gpu, pile, 1000.0);
  GradeParams params = player_params(1000.0);
  params.look_mixes = pile.mixes;
  print("whole chain", table_gaps(gpu, params, false));
}

}  // namespace
