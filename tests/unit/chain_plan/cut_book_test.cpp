// The cut book (chain/plan/cut_book.h): the pre-analysis shots say whether a pair spans a cut, or nothing
// outside their timeline.
#include "chain/plan/cut_book.h"

#include <cstddef>
#include <optional>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "media/shot_cutter.h"

using namespace kirari::app::play;
using kirari::media::Shot;
using kirari::media::ShotCutter;
using kirari::media::ShotFrame;

namespace {

Shot shot(std::int64_t start_ms, std::int64_t end_ms, bool cut_before = true) {
  Shot s;
  s.start_us = start_ms * 1000;
  s.end_us = end_ms * 1000;
  s.cut_before = cut_before;
  return s;
}

constexpr std::int64_t kFrame = 41'667;  // 24 fps

// Uniform images, one luma each, cut as the pre-analysis does.
std::vector<Shot> cut(const std::vector<float>& lumas) {
  ShotCutter cutter;
  std::vector<Shot> shots;
  std::int64_t pts_us = 0;
  for (const float luma : lumas) {
    ShotFrame frame;
    frame.pts_us = pts_us;
    frame.histogram.at(static_cast<std::size_t>(luma * kirari::media::kShotBins)) = 1.0F;
    frame.grid.fill(luma);
    frame.mean = luma;
    if (auto closed = cutter.push(frame)) shots.push_back(*closed);
    pts_us += kFrame;
  }
  for (const Shot& closed : cutter.finish(pts_us)) shots.push_back(closed);
  return shots;
}

// known_cut between an image and the next.
std::optional<bool> after(const std::vector<Shot>& shots, std::int64_t image) {
  return known_cut(shots, image * kFrame, (image + 1) * kFrame);
}

}  // namespace

TEST_CASE("cuts: same shot, next shot, outside the timeline", "[chain_plan][shots]") {
  // Two shots analysed since a seek (the first without a known cut), a gap, then a shot further on.
  const std::vector<Shot> shots{shot(1000, 2000, false), shot(2000, 3000), shot(5000, 6000)};
  CHECK(known_cut(shots, 1100'000, 1141'000) == false);
  CHECK(known_cut(shots, 1980'000, 2020'000) == true);
  CHECK_FALSE(known_cut(shots, 900'000, 1020'000));   // a before the timeline
  CHECK_FALSE(known_cut(shots, 2980'000, 3020'000));  // b in the gap
  CHECK_FALSE(known_cut(shots, 2900'000, 5010'000));  // b's shot does not touch a's
  CHECK_FALSE(known_cut(shots, 2020'000, 2020'000));  // not a pair
}

TEST_CASE("cuts: a shot that swallowed a short shot's cuts says nothing inside", "[chain_plan][shots]") {
  // A montage of two-image shots merged into one: the measurement decides there, not "same shot".
  std::vector<Shot> shots{shot(0, 2000), shot(2000, 4000)};
  shots.at(0).cut_inside = true;
  CHECK_FALSE(known_cut(shots, 1000'000, 1041'000));
  CHECK(known_cut(shots, 2083'000, 2125'000) == false);
  CHECK(known_cut(shots, 1980'000, 2020'000) == true);
}

TEST_CASE("cuts: a flash kept in a shot does not say same shot at its edges", "[chain_plan][shots]") {
  // An impact of one to three images stays in the shot, for the grade; it jumps as far as a cut all the same:
  // "same shot" would have the interpolation blend it with the drawings around it.
  for (int held = 1; held <= 3; ++held) {
    CAPTURE(held);
    std::vector<float> lumas(60, 0.15F);
    for (int i = 30; i < 30 + held; ++i) lumas.at(static_cast<std::size_t>(i)) = 0.95F;
    const std::vector<Shot> shots = cut(lumas);
    REQUIRE(shots.size() == 1);
    for (int i = 29; i < 30 + held; ++i) CHECK(after(shots, i) == std::nullopt);  // in, held, out
    // The rest of the shot keeps its answer, which sets aside the cuts motion makes RIFE see.
    CHECK(after(shots, 10) == false);
    CHECK(after(shots, 28) == false);
    CHECK(after(shots, 30 + held) == false);
  }
  // On the last images of the video, nothing says whether it was one: not the same shot either.
  std::vector<float> lumas(60, 0.15F);
  lumas.at(58) = lumas.at(59) = 0.95F;
  const std::vector<Shot> shots = cut(lumas);
  REQUIRE(shots.size() == 1);
  CHECK(after(shots, 57) == std::nullopt);
  CHECK(after(shots, 56) == false);
}

TEST_CASE("cuts: an analysis start is not a known cut", "[chain_plan][shots]") {
  const std::vector<Shot> shots{shot(0, 1000), shot(1000, 2000, false)};
  CHECK_FALSE(known_cut(shots, 980'000, 1020'000));
}

TEST_CASE("cuts: the empty book says nothing, filled it answers", "[chain_plan][shots]") {
  CutBook book;
  CHECK_FALSE(book.active());
  CHECK_FALSE(book.cut_between(0, 40'000));
  const std::vector<Shot> shots{shot(0, 1000), shot(1000, 2000)};
  book.set_shots(shots);
  CHECK(book.active());
  CHECK(book.cut_between(980'000, 1020'000) == true);
  CHECK(book.cut_between(100'000, 140'000) == false);
}
