// The cut book (chain/plan/cut_book.h): the pre-analysis shots say whether a pair spans a cut, or nothing
// outside their timeline.
#include "chain/plan/cut_book.h"

#include <vector>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play;
using kirari::media::Shot;

namespace {

Shot shot(std::int64_t start_ms, std::int64_t end_ms, bool cut_before = true) {
  Shot s;
  s.start_us = start_ms * 1000;
  s.end_us = end_ms * 1000;
  s.cut_before = cut_before;
  return s;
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
