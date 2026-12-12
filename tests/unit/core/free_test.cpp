// mode Rapide : la grille libre (core/free_grid.h) et la régulation par contre-pression (core/free_rate.h).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <random>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/free_grid.h"
#include "core/free_rate.h"
#include "core/vsync_phase.h"

using namespace kirari::core;

namespace {

SourceStamp stamp(std::uint32_t id, std::int64_t pts, std::uint32_t epoch = 0) {
  return {.id = {id}, .pts_us = pts, .epoch = epoch};
}

constexpr std::int64_t kSourcePeriod = 41'708;  // 23,976 i/s

}  // namespace

TEST_CASE("free grid : l'origine émet la source seule", "[free]") {
  FreeGrid grid;
  const CadenceStep step = grid.push(stamp(1, 0), {});
  CHECK(step.event == GridEvent::Start);
  REQUIRE(step.instants().size() == 1);
  CHECK(step.instants()[0].is_source());
  CHECK(step.instants()[0].pts_us == 0);
}

TEST_CASE("free grid : instants dans (g, d], strictement croissants, écart au moins le pas", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.ready_us = INT64_MIN, .min_gap_us = 6'000, .step_us = 9'000};
  const CadenceStep step = grid.push(stamp(2, kSourcePeriod), inputs);
  REQUIRE(step.event == GridEvent::Pair);
  const auto instants = step.instants();
  REQUIRE(instants.size() == 4);  // 6, 15, 24 et 33 ms : le pas du GPU, sans sauter à la source
  std::int64_t previous = 0;
  for (std::size_t i = 0; i < instants.size(); ++i) {
    const std::int64_t pts = *instants[i].pts_us;
    CHECK(pts > previous);
    CHECK(pts <= kSourcePeriod);
    CHECK(instants[i].t.den == kSourcePeriod);
    CHECK(instants[i].t.num == pts);
    CHECK(pts - previous == (i == 0 ? 6'000 : 9'000));
    previous = pts;
  }
}

TEST_CASE("free grid : un instant tout près de la source droite devient la source", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.ready_us = 40'000, .min_gap_us = 6'000, .step_us = 9'000};
  const CadenceStep step = grid.push(stamp(2, kSourcePeriod), inputs);
  REQUIRE(step.instants().size() == 1);
  CHECK(step.instants()[0].is_source());
  CHECK(*step.instants()[0].pts_us == kSourcePeriod);
  // La paire suivante repart un pas plus loin.
  const CadenceStep next = grid.push(stamp(3, 2 * kSourcePeriod), inputs);
  CHECK(*next.instants()[0].pts_us == kSourcePeriod + 9'000);
}

TEST_CASE("free grid : jamais avant l'horloge prédite", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.ready_us = 20'000, .min_gap_us = 6'000, .step_us = 8'000};
  const CadenceStep step = grid.push(stamp(2, kSourcePeriod), inputs);
  for (const OutputInstant& at : step.instants()) {
    if (!at.is_source()) CHECK(*at.pts_us >= 20'000);
  }
  CHECK(step.instants().size() >= 2);
}

TEST_CASE("free grid : une paire déjà passée n'émet que la source", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.ready_us = kSourcePeriod + 5'000, .min_gap_us = 6'000, .step_us = 8'000};
  const CadenceStep step = grid.push(stamp(2, kSourcePeriod), inputs);
  REQUIRE(step.instants().size() == 1);
  CHECK(step.instants()[0].is_source());
}

TEST_CASE("free grid : sans mesure, deux instants par paire ; au plus dix", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const CadenceStep two = grid.push(stamp(2, kSourcePeriod), FreeInputs{.min_gap_us = 1'000});
  CHECK(two.instants().size() == 2);
  // Un pas minuscule : la paire est bornée à kMaxInstantsPerPair instants.
  const CadenceStep many = grid.push(stamp(3, 2 * kSourcePeriod), FreeInputs{.min_gap_us = 1, .step_us = 10});
  CHECK(many.instants().size() <= kMaxInstantsPerPair);
}

TEST_CASE("free grid : le moteur borne les instants par paire et le tau reste dans ]0, 1[", "[free]") {
  for (const std::size_t limit : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{6}}) {
    FreeGrid grid;
    grid.push(stamp(1, 0), {});
    for (std::uint32_t k = 1; k <= 30; ++k) {
      const FreeInputs inputs{.min_gap_us = 1'000, .step_us = 2'000, .max_instants = limit};
      const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
      CHECK(step.instants().size() <= limit);
      CHECK(step.instants().size() >= 1);
      for (const OutputInstant& at : step.instants()) {
        const double tau = static_cast<double>(at.t.num) / static_cast<double>(at.t.den);
        CHECK(tau > 0.0);
        CHECK(tau <= 1.0);
        if (!at.is_source()) CHECK(tau < 1.0);
      }
    }
  }
}

TEST_CASE("free grid : la phase se reporte d'une paire à l'autre", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.min_gap_us = 6'000, .step_us = 13'000};
  std::int64_t previous = 0;
  std::int64_t worst = 0;
  for (std::uint32_t k = 1; k <= 20; ++k) {
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    for (const OutputInstant& at : step.instants()) {
      const std::int64_t pts = *at.pts_us;
      CHECK(pts > previous);
      worst = std::max(worst, pts - previous);
      previous = pts;
    }
  }
  // Aucun trou plus grand que le pas : la phase continue à travers les sources.
  CHECK(worst <= 13'000 + 13'000 / 4);
}

TEST_CASE("free grid : pts qui ne croît pas ou époque nouvelle : origine", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 1'000), {});
  CHECK(grid.push(stamp(2, 1'000), {}).event == GridEvent::PtsNotIncreasing);
  CHECK(grid.push(stamp(3, 500, 1), {}).event == GridEvent::NewEpoch);
  CHECK(grid.push(stamp(4, 400, 0), {}).event == GridEvent::Stale);
  CHECK(grid.push(SourceStamp{.id = {5}, .pts_us = std::nullopt, .epoch = 1}, {}).event ==
        GridEvent::InvalidPts);
  CHECK(grid.flush(0).error().code == kirari::RefusalCode::SequenceOrder);
}

TEST_CASE("free rate : le pas suit le temps de service mesuré avec 10 % de marge", "[free]") {
  FreeRate rate;
  rate.set_min_gap(6'000);
  rate.reset(0);
  CHECK(rate.step_us(1'000'000) == 0);  // pas de mesure
  const std::int64_t now = 5'000'000;
  rate.cost(4, 4 * 10'000, now);
  CHECK(rate.step_us(now) == 10'000);
  // Un coût plus bas que l'écart minimal : l'écran borne.
  FreeRate fast;
  fast.set_min_gap(6'000);
  fast.cost(4, 4 * 2'000, now);
  CHECK(fast.step_us(now) == 6'000);
  // Une image interpolée seule se mesure aussi (A12-12, free_starved_test.cpp).
  FreeRate lone;
  lone.cost(1, 50'000, now);
  CHECK(lone.step_us(now) == 50'000);
  // Démarrage : chaque mesure compte, bornée à une demi-paire, et la suit à moitié vers le bas aussi.
  FreeRate start;
  start.set_min_gap(6'000);
  start.reset(0);
  start.cost(1, 80'000, 100'000);  // une passe qui chauffe
  CHECK(start.info(100'000).service_us == 20'000);
  start.cost(4, 4 * 3'000, 200'000);
  CHECK(start.info(200'000).service_us == 11'500);
  for (int i = 0; i < 10; ++i) start.cost(4, 4 * 3'000, 300'000);
  CHECK(start.step_us(300'000) == 6'000);  // l'écran borne dès la première seconde
}

TEST_CASE("free rate : monte vite, descend lentement", "[free]") {
  FreeRate rate;
  const std::int64_t now = 5'000'000;
  rate.cost(2, 2 * 10'000, now);
  rate.cost(2, 2 * 20'000, now);
  CHECK(rate.info(now).service_us >= 16'000);  // une scène lourde passe presque tout de suite
  FreeRate slow;
  slow.cost(2, 2 * 20'000, now);
  slow.cost(2, 2 * 10'000, now);
  CHECK(slow.info(now).service_us >= 18'000);  // et une scène légère s'installe lentement
}

TEST_CASE("free rate : un à-coup isolé ne fait pas bondir l'écart", "[free]") {
  // Journal d'une lecture réelle : 6,1 ms par image, puis une passe à 66 ms (le GPU qui sort d'un plan fixe).
  FreeRate rate;
  rate.set_min_gap(6'061);
  const std::int64_t now = 5'000'000;
  for (int k = 0; k < 20; ++k) rate.cost(2, 2 * 5'000, now);
  rate.cost(2, 2 * 66'000, now);
  CHECK(rate.info(now).service_us == 8'000);  // 5 + 0,6 × (10 − 5) ms : au double, pas à 66 ms
  CHECK(rate.step_us(now) == 8'000);
  // Une scène lourde qui dure double à chaque paire : 40 ms tenues en quatre paires.
  for (int k = 0; k < 4; ++k) rate.cost(2, 2 * 40'000, now);
  CHECK(rate.info(now).service_us > 30'000);
}

TEST_CASE("free rate : une passe après un plan fixe ne fait pas monter l'écart", "[free]") {
  // Journal d'une lecture réelle (rc.27) : 6,1 ms par image, puis des passes de 24 à 44 ms, chacune après
  // un plan fixe, en tenant les dessins.
  FreeRate rate;
  rate.set_min_gap(6'061);
  std::int64_t now = 5'000'000;
  for (int k = 0; k < 20; ++k, now += 20'000) rate.cost(2, 2 * 5'000, now);
  for (int k = 0; k < 5; ++k) {
    now += 2'000'000;
    rate.cost(2, 2 * 40'000, now);
  }
  CHECK(rate.info(now).service_us == 5'000);
  // Une scène lourde enchaîne ses paires : dès la deuxième, l'estimation monte.
  rate.cost(2, 2 * 40'000, now + 20'000);
  CHECK(rate.info(now).service_us == 8'000);
}

TEST_CASE("free rate : les pertes d'une passe après un plan fixe ne poussent pas la pression", "[free]") {
  FreeRate rate;
  rate.set_min_gap(6'061);
  std::int64_t now = 5'000'000;
  for (int k = 0; k < 20; ++k, now += 20'000) rate.cost(2, 2 * 5'000, now);
  now += 2'000'000;
  rate.cost(2, 2 * 60'000, now);  // le GPU sort de ses fréquences de repos : des images manquent
  rate.missed(now + 400'000, 5);
  CHECK(rate.pressure(now + 400'000) == 1.0);
  CHECK(rate.info(now + 400'000).lost == 5);
  // Des pertes qui durent, loin de cette paire, la poussent.
  for (int k = 0; k < 50; ++k) rate.cost(2, 2 * 5'000, now + 400'000 + k * 20'000);
  rate.missed(now + 1'500'000, 1);
  CHECK(rate.pressure(now + 1'500'000) > 1.0);
}

TEST_CASE("free rate : le mouvement fort annoncé se planifie sur son propre temps de service", "[free]") {
  FreeRate rate;
  rate.set_min_gap(1'000);
  const std::int64_t now = 5'000'000;
  rate.cost(6, 6 * 3'000, now);  // paires calmes : le milieu et les poses
  CHECK(rate.step_us(now) == 3'000);
  // Pas encore de paire lourde mesurée : la calme × kHeavyGuess.
  CHECK(rate.step_us(now, true) == 6'000);
  rate.cost(6, 6 * 9'000, now, true);  // RIFE à chaque instant
  CHECK(rate.step_us(now, true) == 9'000);
  CHECK(rate.step_us(now) == 3'000);  // les paires calmes gardent leur temps
  CHECK(rate.info(now).heavy_service_us == 9'000);
  // Une paire lourde ne se planifie jamais plus serrée qu'une calme.
  FreeRate odd;
  odd.cost(2, 2 * 8'000, now);
  odd.cost(2, 2 * 2'000, now, true);
  CHECK(odd.step_us(now, true) == odd.step_us(now));
}

TEST_CASE("free rate : la contre-pression élargit tout de suite et ne se relâche qu'après 1 s", "[free]") {
  FreeRate rate;
  const std::int64_t t0 = 5'000'000;
  rate.cost(2, 2 * 10'000, t0);
  const std::int64_t calm = rate.step_us(t0);
  rate.missed(t0, 1);
  const std::int64_t pressed = rate.step_us(t0);
  CHECK(pressed > calm);
  CHECK(rate.step_us(t0 + 900'000) == pressed);   // rien ne bouge avant 1 s
  CHECK(rate.step_us(t0 + 4'000'000) < pressed);  // puis ça se relâche
  CHECK(rate.step_us(t0 + 60'000'000) == calm);   // jusqu'au calme
  for (int i = 0; i < 30; ++i) rate.missed(t0 + 1'000 * i, 5);
  CHECK(rate.pressure(t0 + 30'000) <= FreeRate::kPressureMax);
}

// D04-6 (M2) : une rafale compte au plus cinq pertes ; sinon une seule saccade porterait la pression au
// plafond.
TEST_CASE("free rate : une rafale de vingt pertes ne compte que pour cinq", "[free]") {
  FreeRate rate;
  rate.missed(5'000'000, 20);
  CHECK(rate.pressure(5'000'000) == Catch::Approx(std::pow(FreeRate::kPressureStep, 5.0)));
  CHECK(rate.pressure(5'000'000) < FreeRate::kPressureMax);
  CHECK(rate.info(5'000'000).lost == 20);  // le compte du journal, lui, est entier
}

// D04-6 (M3) : un seek pendant le démarrage ne raccourcit pas la mise en route.
TEST_CASE("free rate : un settle n'écourte pas une attente plus longue", "[free]") {
  FreeRate rate;
  rate.reset(0);  // le démarrage ignore les pertes kStartUs
  rate.settle(1'000'000);
  rate.missed(3'000'000, 1);  // après le settle, mais pendant le démarrage
  CHECK(rate.pressure(3'000'000) == 1.0);
  rate.missed(FreeRate::kStartUs + 1, 1);
  CHECK(rate.pressure(FreeRate::kStartUs + 1) > 1.0);
}

TEST_CASE("free : dix minutes simulées, GPU de 67 à 55 puis 120 i/s, sans dérive ni retard", "[free]") {
  // Horloge maître synthétique à la vitesse 1. Le GPU sert les images une à une ; la paire est préparée
  // 120 ms avant son pts (file de décodage), le retard vidéo est le temps de service d'une image.
  FreeGrid grid;
  FreeRate rate;
  const std::int64_t min_gap = 6'060;  // 165 Hz
  rate.set_min_gap(min_gap);
  rate.reset(0);
  const auto service_at = [](std::int64_t t) -> std::int64_t {
    const std::int64_t s = t / 1'000'000;
    if (s < 200) return 14'925;  // 67 i/s
    if (s < 400) return 18'182;  // 55 i/s
    return 8'333;                // 120 i/s
  };
  std::int64_t gpu_free = 0;  // instant où le GPU finit sa file
  std::int64_t last_pts = -1;
  std::int64_t images = 0;
  std::int64_t late = 0;
  std::int64_t sources = 0;
  std::vector<std::int64_t> per_phase(3, 0);
  std::int64_t pts = 0;
  grid.push(stamp(0, 0), {});
  constexpr std::int64_t kTotal = 600'000'000;
  for (std::uint32_t id = 1; pts < kTotal; ++id) {
    pts += kSourcePeriod;
    const std::int64_t now = std::max(gpu_free, pts - 120'000);  // l'horloge maître = le temps hôte
    const std::int64_t service = service_at(now);
    const std::int64_t step = rate.step_us(now);
    const FreeInputs inputs{.ready_us = now + service, .min_gap_us = min_gap, .step_us = step};
    const CadenceStep out = grid.push(stamp(id, pts), inputs);
    const auto instants = out.instants();
    REQUIRE_FALSE(instants.empty());
    for (const OutputInstant& at : instants) {
      const std::int64_t value = *at.pts_us;
      REQUIRE(value > last_pts);
      REQUIRE(value <= pts);
      REQUIRE(value > pts - kSourcePeriod);
      last_pts = value;
      // L'image est prête quand le GPU l'a servie : jamais après son instant.
      gpu_free = std::max(gpu_free, now) + service;
      if (!at.is_source() && gpu_free > value + 2'000) ++late;
      ++images;
      per_phase[static_cast<std::size_t>(std::min<std::int64_t>(now / 200'000'000, 2))]++;
    }
    rate.produced(static_cast<int>(instants.size()), now);
    if (instants.size() >= 2)
      rate.cost(static_cast<int>(instants.size()), service * static_cast<std::int64_t>(instants.size()), now);
    ++sources;
  }
  // La vidéo a gardé sa vitesse : chaque pts émis est exact et la fin du film est atteinte, sans dérive.
  CHECK(pts - last_pts < 30'000);  // la dernière image émise est à un pas de la dernière source, pas plus
  CHECK(sources == pts / kSourcePeriod);
  // Le débit suit le GPU : à peu près 1/(1,1·service) en dessous de l'écran, borné par lui au-dessus.
  const double fps0 = static_cast<double>(per_phase[0]) / 200.0;
  const double fps1 = static_cast<double>(per_phase[1]) / 200.0;
  const double fps2 = static_cast<double>(per_phase[2]) / 200.0;
  CHECK(fps0 > 50.0);
  CHECK(fps0 < 66.0);
  CHECK(fps1 > 42.0);
  CHECK(fps1 < 54.0);
  CHECK(fps2 > 80.0);
  CHECK(fps2 < 121.0);
  CHECK(late * 100 < images);  // moins de 1 % d'images terminées après leur instant
}

// ---- Écran à fréquence fixe (sans VRR) : les instants tombent sur les vsyncs ----

namespace {

constexpr std::int64_t kVsync = 16'667;  // 60 Hz

std::int64_t off_grid(std::int64_t pts, std::int64_t origin, std::int64_t period) {
  const std::int64_t r = ((pts - origin) % period + period) % period;
  return std::min(r, period - r);
}

}  // namespace

TEST_CASE("free grid vsync : instants multiples de la période d'écran à la phase près", "[free][vsync]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const std::int64_t origin = 4'321;
  const FreeInputs inputs{
      .min_gap_us = kVsync, .step_us = 12'000, .vsync_period_us = kVsync, .vsync_origin_us = origin};
  std::int64_t previous = 0;
  for (std::uint32_t k = 1; k <= 60; ++k) {
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    for (const OutputInstant& at : step.instants()) {
      const std::int64_t pts = *at.pts_us;
      CHECK(pts > previous);
      CHECK(pts - previous >= kVsync - kVsync / 8);  // au moins un vsync entre deux images
      // Dans la paire ; la source droite, au vsync qui la suit de moins d'une demi-période (B12-04).
      CHECK(pts <= k * kSourcePeriod + (at.is_source() ? kVsync / 2 : 0));
      if (!at.is_source()) CHECK(off_grid(pts, origin, kVsync) == 0);
      previous = pts;
    }
  }
}

TEST_CASE("free grid vsync : un GPU plus lent laisse l'image tenue des vsyncs de plus", "[free][vsync]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  // Un pas de 40 ms (GPU à 25 i/s) sur un écran de 60 Hz : une image tous les 40 ms en moyenne, jamais entre
  // deux vsyncs.
  const FreeInputs inputs{
      .min_gap_us = kVsync, .step_us = 40'000, .vsync_period_us = kVsync, .vsync_origin_us = 0};
  // Le pas borne les images calculées ; les sources montrées telles quelles (B12-04) ne passent pas par le
  // réseau et ne comptent pas.
  std::int64_t count = 0;
  std::int64_t last = 0;
  for (std::uint32_t k = 1; k <= 240; ++k) {
    const CadenceStep step =
        grid.push(stamp(k + 1, k * kSourcePeriod), inputs);  // gcc-13 : pas de référence sur un temporaire
    for (const OutputInstant& at : step.instants()) {
      last = *at.pts_us;
      if (at.is_source()) continue;
      CHECK(off_grid(*at.pts_us, 0, kVsync) == 0);
      ++count;
    }
  }
  const double fps = static_cast<double>(count) * 1e6 / static_cast<double>(last);
  CHECK(fps > 20.0);
  CHECK(fps < 26.0);
  // Séance du 19/11, 165 Hz sans VRR : un pas de 6,53 ms, à peine plus long que la période, garde sa
  // cadence (153 i/s, sources comprises). Recaler le pas sur chaque vsync monté en faisait 120.
  {
    FreeGrid fast;
    fast.push(stamp(1, 0), {});
    const std::int64_t period = 6'061;
    const FreeInputs at_165{
        .min_gap_us = period, .step_us = 6'530, .vsync_period_us = period, .vsync_origin_us = 777};
    std::int64_t images = 0;
    std::int64_t previous = 0;
    for (std::uint32_t k = 1; k <= 480; ++k) {
      const CadenceStep step = fast.push(stamp(k + 1, k * kSourcePeriod), at_165);
      for (const OutputInstant& at : step.instants()) {
        CHECK(*at.pts_us - previous >= period);  // jamais deux images pour un même vsync
        previous = *at.pts_us;
        ++images;
      }
    }
    const double rate = static_cast<double>(images) * 1e6 / static_cast<double>(previous);
    CHECK(rate > 148.0);
    CHECK(rate < 156.0);
  }
  // Une paire déjà passée (horloge prédite) : la source seule, l'image précédente reste tenue.
  const CadenceStep late =
      grid.push(stamp(300, 241 * kSourcePeriod), FreeInputs{.ready_us = 241 * kSourcePeriod + 1,
                                                            .min_gap_us = kVsync,
                                                            .step_us = 12'000,
                                                            .vsync_period_us = kVsync});
  REQUIRE(late.instants().size() == 1);
  CHECK(late.instants()[0].is_source());
}

TEST_CASE("free grid vsync : la source seule d'une paire sans instant tombe aussi sur un vsync",
          "[free][vsync]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  // Un pas de 100 ms (GPU à 10 i/s) : bien des paires n'ont aucun instant, la source y paraît seule. Hors de
  // la grille, elle pouvait viser le vblank de l'image d'avant (une image comptée manquée à tort).
  const std::int64_t origin = 1'234;
  const FreeInputs inputs{
      .min_gap_us = kVsync, .step_us = 100'000, .vsync_period_us = kVsync, .vsync_origin_us = origin};
  std::int64_t previous = 0;
  int alone = 0;
  for (std::uint32_t k = 1; k <= 120; ++k) {
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    if (step.instants().size() == 1 && step.instants()[0].is_source()) ++alone;
    for (const OutputInstant& at : step.instants()) {
      CHECK(off_grid(*at.pts_us, origin, kVsync) == 0);
      CHECK(*at.pts_us - previous >= kVsync - kVsync / 8);  // jamais deux images pour un même vsync
      if (at.is_source())
        CHECK(std::abs(*at.pts_us - static_cast<std::int64_t>(k) * kSourcePeriod) <= kVsync);
      previous = *at.pts_us;
    }
  }
  CHECK(alone > 30);
}

TEST_CASE("vsync phase : suit la phase des présentations et rend le vsync le plus proche", "[free][vsync]") {
  VsyncPhase phase;
  CHECK(phase.nearest(1'000'000) == 1'000'000);  // inconnue
  phase.set_period(kVsync);
  const std::int64_t offset = 5'000;
  for (int k = 0; k < 200; ++k) phase.note(offset + k * kVsync + (k % 3 - 1) * 300);  // gigue de ±0,3 ms
  REQUIRE(phase.known());
  const std::int64_t snapped = phase.nearest(100 * kVsync + 7'000);
  CHECK(off_grid(snapped, offset, kVsync) <= 300);
  CHECK(std::abs(snapped - (100 * kVsync + 7'000)) <= kVsync / 2 + 300);
}

TEST_CASE("free vsync : dix minutes simulées, horloge qui dérive de ±0,1 %, sans dérive de phase",
          "[free][vsync]") {
  for (const double drift : {+0.001, -0.001}) {
    // Le temps de contenu avance de (1 + drift) par µs d'hôte (horloge audio contre horloge de l'écran) ; les
    // vsyncs réels sont à 3 ms + k × période (hôte), vus avec une gigue de ±0,2 ms.
    const auto media_at = [drift](std::int64_t host) {
      return static_cast<std::int64_t>(std::llround(static_cast<double>(host) * (1.0 + drift)));
    };
    const std::int64_t delay = 20'000;
    const std::int64_t true_origin = 3'000;
    FreeGrid grid;
    VsyncPhase phase;
    phase.set_period(kVsync);
    std::int64_t vsync_index = 0;  // les vsyncs notés jusqu'ici
    std::int64_t previous = -1;
    std::int64_t worst = 0;
    std::int64_t images = 0;
    std::int64_t pts = 0;
    grid.push(stamp(0, 0), {});
    for (std::uint32_t id = 1; pts < 600'000'000; ++id) {
      pts += kSourcePeriod;
      // La paire est préparée 150 ms avant son pts (hôte).
      const auto host_now = static_cast<std::int64_t>(static_cast<double>(pts) / (1.0 + drift)) - 150'000;
      while (true_origin + (vsync_index + 1) * kVsync <= host_now) {
        ++vsync_index;
        phase.note(true_origin + vsync_index * kVsync + (vsync_index % 3 - 1) * 200);
      }
      if (!phase.known()) {
        grid.push(stamp(id, pts), {});
        continue;
      }
      const std::int64_t anchor = phase.nearest(host_now) + delay + kVsync / 2;
      const FreeInputs inputs{
          .ready_us = media_at(host_now) + 15'000,
          .min_gap_us = kVsync,
          .step_us = 22'000,
          .vsync_period_us = static_cast<std::int64_t>(std::llround(kVsync * (1.0 + drift))),
          .vsync_origin_us = media_at(anchor)};
      const CadenceStep step = grid.push(stamp(id, pts), inputs);
      for (const OutputInstant& at : step.instants()) {
        const std::int64_t value = *at.pts_us;
        REQUIRE(value > previous);
        previous = value;
        ++images;
        if (at.is_source()) continue;
        // Le vsync réel de cette image : son pts ramené à l'hôte, moins le délai et une demi-période.
        const double host =
            static_cast<double>(value) / (1.0 + drift) - static_cast<double>(delay + kVsync / 2);
        const double r =
            std::fmod(host - static_cast<double>(true_origin) + 1e12, static_cast<double>(kVsync));
        worst = std::max(worst, static_cast<std::int64_t>(std::min(r, static_cast<double>(kVsync) - r)));
      }
    }
    CHECK(images > 20'000);
    CHECK(worst < 1'000);  // jamais à plus d'1 ms de son vsync pendant dix minutes
  }
}

TEST_CASE("free grid vsync : la source tombée près d'un vsync s'y montre telle quelle (P3.37)",
          "[free][vsync]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{
      .min_gap_us = kVsync, .step_us = 12'000, .vsync_period_us = kVsync, .vsync_origin_us = 0};
  int sources = 0;
  for (std::uint32_t k = 1; k <= 48; ++k) {
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    for (const OutputInstant& at : step.instants()) {
      CHECK(off_grid(*at.pts_us, 0, kVsync) == 0);  // toujours sur un vsync, source comprise
      if (at.is_source()) ++sources;
    }
  }
  CHECK(sources >= 12);  // une source sur deux au moins tombe à moins d'une demi-période d'un vsync
}

TEST_CASE("A12-03 : des instants quelconques ne font jamais une phase", "[free][vsync]") {
  // Des présentations à heure arbitraire (niveau Open, écart de plusieurs vsyncs : l'heure suit la
  // soumission, pas l'écran) : la phase reste inconnue. Le tirage est rng() % kVsync : la suite de
  // std::mt19937 est fixée par la norme, celle de std::uniform_int_distribution ne l'est pas (libc++ et
  // libstdc++ ne tirent pas les mêmes nombres, et le test ne disait pas la même chose sur macOS).
  const auto fooled = [](unsigned seed, int notes) {
    std::mt19937 rng(seed);
    VsyncPhase phase;
    phase.set_period(kVsync);
    int known = 0;
    for (int k = 0; k < notes; ++k) {
      phase.note(k * 7 * kVsync + static_cast<std::int64_t>(rng() % kVsync));
      if (phase.known()) ++known;
    }
    CHECK(phase.nearest(123'456) == 123'456);  // inconnue : l'instant demandé, sans calage
    return known;
  };
  // Dix minutes, cinq tirages.
  for (const unsigned seed : {1U, 2U, 3U, 4U, 5U}) {
    INFO("tirage " << seed);
    CHECK(fooled(seed, 14'400) == 0);
  }
  // Le départ, où la moyenne pèse le moins : 2 000 tirages. Avec kMinNotes à 8, quatre d'entre eux (dont
  // le 147) donnaient une phase pour un ou deux instants.
  int total = 0;
  for (unsigned seed = 1; seed <= 2'000; ++seed) total += fooled(seed, 200);
  CHECK(total == 0);
}

TEST_CASE("A12-03 : la phase se connaît après quelques vsyncs qui s'accordent, pas avant", "[free][vsync]") {
  VsyncPhase phase;
  phase.set_period(kVsync);
  const std::int64_t offset = 4'321;
  for (int k = 0; k < VsyncPhase::kMinNotes - 1; ++k) {
    phase.note(offset + k * 5 * kVsync);
    CHECK_FALSE(phase.known());
  }
  phase.note(offset + 40 * kVsync);
  REQUIRE(phase.known());
  CHECK(std::abs(phase.nearest(100 * kVsync + offset + 900) - (100 * kVsync + offset)) <= 1);
  // Autour de zéro (la phase passe la couture du cercle) : pas de saut d'une demi-période.
  VsyncPhase seam;
  seam.set_period(kVsync);
  for (int k = 0; k < 50; ++k) seam.note(k * kVsync + (k % 2 == 0 ? 150 : -150) + 10 * kVsync);
  REQUIRE(seam.known());
  CHECK(std::abs(seam.nearest(200 * kVsync + 400) - 200 * kVsync) <= 160);
  // Une autre période : tout repart.
  seam.set_period(kVsync + 100);
  CHECK_FALSE(seam.known());
}
