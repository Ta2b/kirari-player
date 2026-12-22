// Shot-by-shot Auto (chain/plan/shot_plan.h): each shot's choice from its rhythm, the inheritance of shots
// that are too short or have no cut before them, and the book the gpu stage reads.
#include "chain/plan/shot_plan.h"

#include <memory>
#include <optional>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play;
using kirari::media::Shot;
using kirari::media::ShotRhythm;

namespace {

Shot shot(std::int64_t start_ms, std::int64_t end_ms, ShotRhythm rhythm, bool cut_before = true) {
  Shot s;
  s.start_us = start_ms * 1000;
  s.end_us = end_ms * 1000;
  s.cut_before = cut_before;
  s.rhythm = rhythm;
  return s;
}

}  // namespace

TEST_CASE("shot by shot: choice, inheritance and book", "[chain_plan][shots]") {
  // Limited animation on twos, without grain: DistilDRBA, without TemporalFix.
  const ShotRhythm limited{.pairs = 48, .held = 24, .strong = 1, .grain = 0.4F, .still = 0.8F};
  // Sakuga on ones: RIFE; visible grain on a still background: TemporalFix.
  const ShotRhythm sakuga{.pairs = 48, .held = 2, .strong = 20, .grain = 1.5F, .still = 0.5F};
  // A three-frame flash: too short to judge.
  const ShotRhythm flash{.pairs = 3, .held = 0, .strong = 3};
  // A drawing held on twos but fast stays with RIFE.
  const ShotRhythm fast_twos{.pairs = 48, .held = 24, .strong = 12};

  CHECK(judge_shot(limited) == ShotChoice{.motion = ShotMotion::Drba, .temporal = false});
  CHECK(judge_shot(sakuga) == ShotChoice{.motion = ShotMotion::Rife, .temporal = true});
  CHECK(judge_shot(fast_twos).motion == ShotMotion::Rife);

  const auto shots = std::make_shared<const std::vector<Shot>>(
      std::vector<Shot>{shot(0, 2000, limited), shot(2000, 2125, flash), shot(2125, 4000, sakuga),
                        shot(4000, 6000, limited, false),  // analysis resumed: the real shot goes on
                        shot(8000, 9000, flash)});         // after a gap, too short: the default choice
  const std::vector<ShotChoice> plan = plan_shots(*shots);
  REQUIRE(plan.size() == 5);
  CHECK(plan[0].motion == ShotMotion::Drba);
  CHECK(plan[1].motion == ShotMotion::Drba);  // the flash keeps the previous shot
  CHECK_FALSE(plan[1].judged);
  CHECK(plan[2].motion == ShotMotion::Rife);
  CHECK(plan[3].motion == ShotMotion::Rife);  // without a cut before: never in the middle of a shot
  CHECK_FALSE(plan[3].judged);
  CHECK(plan[4] == ShotChoice{.judged = false});

  ShotPlanBook book;
  CHECK_FALSE(book.active());
  CHECK_FALSE(book.at(1'000'000));
  book.set_shots(shots);
  CHECK(book.active());
  CHECK(book.at(1'000'000)->motion == ShotMotion::Drba);
  CHECK(book.at(3'000'000)->motion == ShotMotion::Rife);
  CHECK_FALSE(book.at(7'000'000));  // the gap
  CHECK(book.cut_between(1'990'000, 2'010'000) == true);
  CHECK(book.cut_between(3'990'000, 4'010'000) == std::nullopt);  // shot without a known cut
  CHECK_FALSE(book.describe(1'000'000).empty());
}

TEST_CASE("shot by shot: a shot without a known cut after a gap inherits", "[chain_plan][shots]") {
  // The analysis resumed after a seek, in the middle of a real shot: it is not judged, it takes the default.
  const ShotRhythm limited{.pairs = 48, .held = 24, .strong = 1, .grain = 0.4F, .still = 0.8F};
  const std::vector<Shot> shots{shot(0, 2000, limited), shot(9000, 12000, limited, false)};
  const std::vector<ShotChoice> plan = plan_shots(shots);
  REQUIRE(plan.size() == 2);
  CHECK(plan[0].motion == ShotMotion::Drba);
  CHECK(plan[1] == ShotChoice{.judged = false});
  // The first shot without a cut before it: the default too.
  CHECK(plan_shots(std::vector<Shot>{shot(0, 2000, limited, false)}).front() == ShotChoice{.judged = false});
}
