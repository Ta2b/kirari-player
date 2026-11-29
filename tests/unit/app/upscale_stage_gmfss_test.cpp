// GMFSS Fortuna Union seul dans l'étage gpu (upscale_gmfss.cpp), sur le backend factice.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "doubles.h"
#include "upscale_rig.h"

namespace kirari::app::play {
using namespace upscale_test;

namespace {

struct GmfssEngines {
  test::FakeEngine pair{
      "gmfss_pair",
      {"frames"},
      {"feature0_1", "motion0_1", "source0_2", "motion0_2", "source0_3", "motion0_3", "feature1_1",
       "motion1_1", "source1_2", "motion1_2", "source1_3", "motion1_3", "half0", "half1"}};
  test::FakeEngine fusion{"gmfss_fusion",
                          {"half0", "half1", "time", "warped0_1", "warped0_2", "warped0_3", "warped1_1",
                           "warped1_2", "warped1_3"},
                          {"out"}};
  GmfssSetup setup(GmfssUse use) { return {.use = use, .pair = &pair, .fusion = &fusion}; }
};

// Une horloge arrêtée au pts que le test choisit, lue comme si elle venait d'être prise.
struct HeldClock final : MasterClock {
  mutable std::mutex mutex;
  std::int64_t media_us = 0;
  ClockSnapshot snapshot() const override {
    const std::scoped_lock lock(mutex);
    return ClockSnapshot{
        .media_us = media_us, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  }
  void hold(std::int64_t us) {
    const std::scoped_lock lock(mutex);
    media_us = us;
  }
};

}  // namespace

TEST_CASE("Étage gpu : GMFSS seul, la fusion à chaque instant, la paire une fois", "[app][stage][gmfss]") {
  Rig rig;
  GmfssEngines gmfss;
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.rife = nullptr;
  s.gmfss = gmfss.setup(GmfssUse::Only);
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(10));
  rig.stage.reset();
  CHECK(rig.reported().empty());
  CHECK(rig.backend.count("engine gmfss_pair") == 3);
  CHECK(rig.backend.count("engine gmfss_fusion") == 6);
  // Chaque paire une seule fois, sur ses deux images, qu'elle soit faite en avance (l'image d'après déjà
  // derrière celle-ci) ou à l'arrivée.
  const std::vector<std::pair<std::uint32_t, std::uint32_t>> fed = rig.backend.gmfss_pairs();
  REQUIRE(fed.size() == 3);
  for (std::size_t i = 0; i < fed.size(); ++i)
    CHECK(fed[i] == std::pair{static_cast<std::uint32_t>(i + 1), static_cast<std::uint32_t>(i + 2)});
  const std::vector<std::string> laned = rig.backend.laned();
  CHECK(std::ranges::count(laned, std::string("pair gmfss_frames")) == 3);
  CHECK(rig.backend.count("engine rife") == 0);
  const std::vector<float> splats = rig.backend.splat_ts();
  REQUIRE(splats.size() == 6);
  for (std::size_t i = 0; i < splats.size(); ++i)
    CHECK(splats[i] == (i % 2 == 0 ? 1.0F / 3.0F : 2.0F / 3.0F));
}

TEST_CASE("Étage gpu : GMFSS seul n'anticipe pas derrière l'horloge et reprend à la demande",
          "[app][stage][gmfss]") {
  const bool relock = GENERATE(false, true);
  // À la seconde valeur, la source droite (160 ms) reste future, mais le milieu (140 ms)
  // serait en retard avec la période de sortie (20 ms). L'horloge ne doit pas anticiper cette paire.
  const std::int64_t expired_media = GENERATE(5 * kPeriodUs, 3 * kPeriodUs + kPeriodUs / 8);
  CAPTURE(relock, expired_media);
  Rig rig;
  GmfssEngines gmfss;
  struct ClockOnFusion final : MasterClock {
    ClockOnFusion(const test::FakeBackend& gpu, bool relocks, std::int64_t expired_at)
        : backend(gpu), relock(relocks), expired_media(expired_at) {}
    const test::FakeBackend& backend;
    bool relock;
    std::int64_t expired_media;
    mutable bool advanced = false;
    mutable std::optional<std::size_t> pairs_at_relock;
    ClockSnapshot snapshot() const override {
      const bool expired =
          backend.count("engine gmfss_fusion") >= 2 && (!relock || !std::exchange(advanced, true));
      if (relock && advanced && !expired && !pairs_at_relock)
        pairs_at_relock = backend.count("engine gmfss_pair");
      return {.media_us = expired ? expired_media : 0,
              .host_us = host_now_us(),
              .rate = 1.0,
              .epoch = 0,
              .valid = true};
    }
  } clock{rig.backend, relock, expired_media};
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.rife = nullptr;
  s.clock = &clock;
  s.gmfss = gmfss.setup(GmfssUse::Only);
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1, false));  // Le slot retenu garantit que la 4 attend déjà derrière la 3.
  rig.feed(2, 2);
  REQUIRE(logged(rig, "engine gmfss_fusion"));
  rig.feed(3, 4);
  rig.release_all();
  REQUIRE(rig.collect(relock ? 7 : 6));
  rig.stage.reset();

  const std::vector<std::string> expected =
      relock ? std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "3-4", "4"}
             : std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "4"};
  CHECK(shape_of(rig.sink.frames()) == expected);
  CHECK(rig.backend.count("engine gmfss_pair") == (relock ? 3 : 2));
  CHECK(rig.backend.count("engine gmfss_fusion") == (relock ? 3 : 2));
  if (relock) {
    // Au recalage, la troisième paire n'a pas été calculée : elle est reprise à la demande.
    REQUIRE(clock.pairs_at_relock);
    CHECK(*clock.pairs_at_relock == 2);
  }
  CHECK(rig.backend.count("engine rife") == 0);
  CHECK(rig.reported().empty());
}

TEST_CASE("Étage gpu : GMFSS seul en Instantané attend le verdict avant de lancer la fusion",
          "[app][stage][gmfss][free]") {
  using namespace std::chrono_literals;
  const bool expires = GENERATE(false, true);
  Rig rig;
  HeldClock clock;
  GmfssEngines gmfss;
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.rife = nullptr;
  s.clock = &clock;
  s.late_fate = true;
  s.gmfss = gmfss.setup(GmfssUse::Only);
  rig.live->set_free(true, kPeriodUs / 2, host_now_us());
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1, false));
  rig.feed(2, 2);
  REQUIRE(logged(rig, "scores_now 1 2"));
  if (expires) clock.hold(10 * kPeriodUs);
  rig.release_all();
  if (!expires) REQUIRE(rig.collect(3));
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (!rig.stage->idle() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
  REQUIRE(rig.stage->idle());
  rig.stage.reset();

  const std::vector<std::string> expected =
      expires ? std::vector<std::string>{"1"} : std::vector<std::string>{"1", "1-2", "2"};
  CHECK(shape_of(rig.sink.frames()) == expected);
  CHECK(rig.backend.count("engine gmfss_pair") == (expires ? 0 : 1));
  CHECK(rig.backend.count("engine gmfss_fusion") == (expires ? 0 : 1));
  CHECK(rig.reported().empty());
}

TEST_CASE("Étage gpu : GMFSS en Instantané reprend à la demande après une grille sans intermédiaire",
          "[app][stage][gmfss][free]") {
  Rig rig;
  HeldClock clock;
  GmfssEngines gmfss;
  auto s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.rife = nullptr;
  s.clock = &clock;
  s.late_fate = true;
  s.gmfss = gmfss.setup(GmfssUse::Only);
  rig.live->set_free(true, kPeriodUs / 2, host_now_us());
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1));
  clock.hold(3 * kPeriodUs / 2);
  rig.feed(2, 2);
  REQUIRE(rig.collect(2));  // La source peut être écrite, mais la grille n'a pas d'instant interpolé.
  CHECK(rig.backend.count("engine gmfss_pair") == 0);
  CHECK(rig.backend.count("engine gmfss_fusion") == 0);
  clock.hold(0);
  rig.feed(3, 3);
  REQUIRE(rig.collect(4));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "2", "2-3", "3"});
  CHECK(rig.backend.gmfss_pairs() == std::vector<std::pair<std::uint32_t, std::uint32_t>>{{2, 3}});
  CHECK(rig.backend.count("engine gmfss_fusion") == 1);
  CHECK(rig.backend.count("engine rife") == 0);
  CHECK(rig.reported().empty());
}

TEST_CASE("Étage gpu : GMFSS reprend les trois banques de B sans recopier leurs caractéristiques",
          "[app][stage][gmfss]") {
  const bool seek = GENERATE(false, true);
  Rig rig;
  GmfssEngines gmfss;
  gmfss.pair.offer_gmfss_reuse();
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1});
  s.rife = nullptr;
  s.gmfss = gmfss.setup(GmfssUse::Only);
  rig.start(std::move(s));
  rig.feed(1, 5);
  REQUIRE(rig.collect(9));
  if (seek) {
    REQUIRE(rig.stage->post(Flush{.epoch = 1}));
    rig.feed(1, 3, 1);
    REQUIRE(rig.collect(14));
  }
  rig.stage.reset();
  CHECK(rig.reported().empty());

  for (int level = 1; level <= 3; ++level) {
    const char* prefix = level == 1 ? "feature" : "source";
    const auto a = rig.backend.targets(std::format("paire GMFSS {}0_{}", prefix, level));
    const auto b = rig.backend.targets(std::format("paire GMFSS {}1_{}", prefix, level));
    REQUIRE(a.size() == (seek ? 6 : 4));
    REQUIRE(a.size() == b.size());
    CHECK(rig.backend.targets(std::format("splat GMFSS source {}", level)) == a);
    CHECK(rig.backend.targets(std::format("splat GMFSS source {}", 4 + level)) == b);
    for (std::size_t pair = 1; pair < a.size(); ++pair) {
      if (seek && pair == 4) {
        CHECK(a[pair] != b[pair - 1]);  // autre époque, même identifiant d'image
        CHECK(a[pair] != a[pair - 1]);
      } else {
        CHECK(a[pair] == b[pair - 1]);
      }
      CHECK(b[pair] != a[pair - 1]);
      CHECK(b[pair] != b[pair - 1]);
    }
  }
}

TEST_CASE("Étage gpu : GMFSS refusé sans ses graphes, ou seul à côté de RIFE", "[app][stage][gmfss]") {
  Rig rig;
  GmfssEngines gmfss;
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1});
  s.gmfss = gmfss.setup(GmfssUse::Only);  // RIFE image reste
  auto both = UpscaleStage::start(rig.init(nullptr), std::move(s));
  REQUIRE_FALSE(both);
  CHECK(both.error().code == RefusalCode::FieldOutOfRange);
  UpscaleSetup missing = rig.setup(true, Factor{.num = 2, .den = 1});
  missing.rife = nullptr;
  missing.gmfss = {.use = GmfssUse::Only};
  auto none = UpscaleStage::start(rig.init(nullptr), std::move(missing));
  REQUIRE_FALSE(none);
  CHECK(none.error().code == RefusalCode::FieldMissing);
}

}  // namespace kirari::app::play
