#include "app/play/session/tally.h"

#include <cstdint>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "app/play/session/frame_stats.h"

using kirari::app::play::FrameStats;
using kirari::app::play::Tally;

TEST_CASE("Tally : centiles d'une lecture entière, au seau près", "[app][stats]") {
  Tally tally;
  CHECK(tally.percentile(95) == 0);
  for (int i = 1; i <= 1000; ++i) tally.add(std::int64_t{i} * 100);  // 0,1 ms à 100 ms
  CHECK(tally.count() == 1000);
  CHECK(tally.percentile(0) == 100);
  CHECK(tally.percentile(100) == 100'000);
  CHECK(tally.median() >= 49'900);
  CHECK(tally.median() <= 50'200);
  CHECK(tally.percentile(95) >= 94'900);
  CHECK(tally.percentile(95) <= 95'200);
  CHECK(tally.mean() == Catch::Approx(50'050.0));
}

TEST_CASE("Tally : les valeurs hors échelle restent bornées par les extrêmes", "[app][stats]") {
  Tally tally;
  tally.add(-5);
  tally.add(5'000'000);
  tally.add(5'000'000);
  CHECK(tally.percentile(0) == -5);
  CHECK(tally.percentile(50) == 5'000'000);
  CHECK(tally.percentile(100) == 5'000'000);
}

TEST_CASE("FrameStats : le retard p95 du banc voit le début de la lecture", "[app][stats]") {
  // Une première moitié saccadée (un retard sur quatre à 60 ms), puis 240 images calmes : la fenêtre
  // glissante l'oublie, pas le total.
  FrameStats stats;
  constexpr std::int64_t kPeriod = 41'708;
  std::int64_t pts = 0;
  for (int i = 0; i < 240; ++i, pts += kPeriod)
    stats.paced(pts, i % 4 == 0 ? 60'000 : 2'000, kPeriod, false, 0);
  for (int i = 0; i < 240; ++i, pts += kPeriod) stats.paced(pts, 2'000, kPeriod, false, 0);
  CHECK(stats.lag.percentile(95) == 2'000);
  CHECK(stats.all_lag.percentile(95) >= 59'000);
  CHECK(stats.all_lag.count() == 480);
}
