#include "chain/run/live_settings.h"

#include <cmath>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

// Une paire de 4 images écrites : `copies` d'entre elles sont des copies à 100 µs, les autres du calcul à 1
// ms.
std::int64_t service_after_pairs(int copies) {
  LiveSettings live;
  live.set_free(true, 1000, 0);
  std::int64_t now = 20'000'000;
  for (std::uint32_t pair = 1; pair <= 40; ++pair) {
    live.auto_expect(pair, 4, 0);
    for (int image = 0; image < 4; ++image) {
      const bool copy = image >= 4 - copies;
      const std::int64_t submitted = now;
      now += copy ? 100 : 1000;
      live.auto_written(image == 3 ? pair : pair - 1, pair, submitted, now, copy);
    }
  }
  return live.free_info(now).service_us;
}

}  // namespace

TEST_CASE("Mode Rapide : les copies ne comptent pas dans le temps de service", "[app][free]") {
  const std::int64_t with_copies = service_after_pairs(2);  // 2 images calculées à 1 ms + 2 copies
  const std::int64_t all_computed = service_after_pairs(0);
  CHECK(with_copies > 900);  // ≈ 1 000 µs : une image calculée, pas (2 000 + 200) / 4 = 550
  CHECK(with_copies < 1100);
  CHECK(all_computed > 900);
}

TEST_CASE("Mode Rapide : une écriture relue hors ordre ne compte pas deux fois", "[app][free]") {
  LiveSettings live;
  live.set_free(true, 1000, 0);
  constexpr std::int64_t start = 20'000'000;
  live.auto_expect(2, 3, 0);
  live.auto_written(1, 2, start + 1000, start + 6000);
  live.auto_written(1, 2, start + 2000, start + 4000);
  live.auto_written(2, 2, start + 3000, start + 8000);
  // La première écriture couvre 5 ms, la seconde est incluse dans cet intervalle, la troisième ajoute 2 ms.
  CHECK(live.free_info(start + 8000).service_us == 2333);
}

TEST_CASE(
    "Mode Rapide : la fenêtre avant soumission au ring et une paire entièrement passée ne sont pas mesurées",
    "[app][free]") {
  LiveSettings live;
  live.set_free(true, 1000, 0);
  constexpr std::int64_t start = 20'000'000;
  live.auto_expect(2, 2, 0);
  // 8 ms hors de l'anneau (réservation du slot, SPAN anticipé, ou les deux).
  live.auto_written(1, 2, start + 8000, start + 10'000);
  live.auto_written(2, 2, start + 10'000, start + 12'000);
  live.auto_expect(3, 2, 0);
  live.auto_unexpect(3, 2);
  CHECK(live.free_info(start + 20'000).service_us == 2000);
}

TEST_CASE("Mode Rapide : la grille des vblanks mesurée prime sur la phase estimée", "[app][free][present]") {
  LiveSettings live;
  live.set_free(true, 6061, 0);
  live.set_vsync(6061, 3'000);  // 165 Hz annoncés, 3 ms entre présentation et affichage
  // Un seul vsync vu ne fait pas une phase (A12-03) ; il en faut plusieurs qui s'accordent.
  live.vsync_note(1'000'000);
  CHECK(live.vsync_grid(1'000'500).period_us == 0);
  for (int k = 1; k < core::VsyncPhase::kMinNotes; ++k) live.vsync_note(1'000'000 + k * 6061);
  const LiveSettings::VsyncGrid estimated = live.vsync_grid(1'000'500);
  CHECK(estimated.period_us == 6061);
  // Une présentation sans vsync vu (0) ne dit rien et ne défait rien.
  live.vsync_note(0);
  CHECK(live.vsync_grid(1'000'500).period_us == 6061);
  // 164,78 Hz mesurés, vblanks affichés à 2 000 000 + k × 6068,7 µs.
  const core::VblankGrid measured{.phase_us = 2'000'000.0, .period_us = 1e6 / 164.78};
  live.vsync_note(1'006'061, measured);
  const LiveSettings::VsyncGrid grid = live.vsync_grid(2'000'000 + 10 * 6069 + 1'000);
  CHECK(grid.period_us == 6069);
  // C12-02 : l'ancre est le vblank même, là où le choix par numéro de vblank (VsyncPicker) tranche net ; à
  // mi-chemin (+ période / 2), chaque instant tombait dans sa bande d'hystérésis.
  CHECK(grid.anchor_host_us == std::llround(measured.at(10)));
  // Sans grille mesurée (niveau Open), la phase estimée revient.
  live.vsync_note(1'012'122);
  CHECK(live.vsync_grid(1'000'500).period_us == 6061);
  // B12-07 : plus aucun vsync vu depuis kStaleUs, la phase a pu glisser : tenue pour inconnue.
  CHECK(live.vsync_grid(1'012'122 + core::VsyncPhase::kStaleUs).period_us == 6061);
  CHECK(live.vsync_grid(1'012'122 + core::VsyncPhase::kStaleUs + 1).period_us == 0);
  // VRR : aucune grille, mesurée ou non.
  live.set_vsync(0, 0);
  live.vsync_note(1'018'183, measured);
  CHECK(live.vsync_grid(1'000'500).period_us == 0);
}

TEST_CASE("Mode Rapide : une paire d'une image ne compte que si elle est interpolée (A12-12)",
          "[app][free]") {
  LiveSettings live;
  live.set_free(true, 1000, 0);
  std::int64_t now = 20'000'000;
  std::uint32_t pair = 0;
  const auto one = [&](LonePair lone, std::int64_t cost_us) {
    ++pair;
    live.auto_expect(pair, 1, 0, false, lone);
    const std::int64_t submitted = now;
    now += cost_us;
    live.auto_written(lone == LonePair::Interpolated ? pair - 1 : pair, pair, submitted, now);
  };
  // Une image interpolée seule : son coût est le temps de service.
  one(LonePair::Interpolated, 20'000);
  CHECK(live.free_info(now).service_us == 20'000);
  // La source d'une coupe ou d'un dessin tenu, bien moins chère : elle ne dit rien.
  for (int i = 0; i < 20; ++i) one(LonePair::Source, 2'000);
  CHECK(live.free_info(now).service_us == 20'000);
  // La source d'une paire affamée par le pas : l'estimation redescend, sans mesure.
  one(LonePair::Starved, 2'000);
  CHECK(live.free_info(now).service_us == 17'600);
}

TEST_CASE("Mode Rapide : le temps de service d'une paire compte l'attente des mesures, pas les copies",
          "[app][free]") {
  LiveSettings live;
  live.set_free(true, 6061, 0);
  std::int64_t now = 20'000'000;
  for (std::uint32_t pair = 1; pair <= 40; ++pair) {
    // Une attente des mesures de 1 ms, puis 22 ms pour la première image et 4 ms par image ; une copie, sans
    // calcul.
    live.auto_expect(pair, 5, 1'000);
    for (int image = 0; image < 5; ++image) {
      const bool copy = image == 4;
      const std::int64_t submitted = now;
      now += copy ? 100 : (image == 0 ? 22'000 : 4'000);
      live.auto_written(pair - 1, pair, submitted, now, copy);
    }
    now += 10'000;  // le GPU attend un slot : rien ne se compte
  }
  const core::FreeInfo info = live.free_info(now);
  const auto [step, gap] = live.free_step(now);
  CHECK(gap == 6061);
  // (1 + 22 + 3 × 4) / 4 ms.
  CHECK(info.service_us == 8'750);
  CHECK(step == std::llround(8'750 * core::FreeRate::kMargin));
}

TEST_CASE("Mode Rapide, essai --marginal-service : la source ne compte pas comme une image interpolée",
          "[app][free][marginal]") {
  LiveSettings live(LiveTrials{.marginal_service = true});
  live.set_free(true, 6061, 0);
  std::int64_t now = 20'000'000;
  for (std::uint32_t pair = 1; pair <= 40; ++pair) {
    // Une attente des mesures de 1 ms, 22 ms pour la première image interpolée, 4 ms pour les deux
    // suivantes, puis la source, déjà agrandie : 0,5 ms (son écriture).
    live.auto_expect(pair, 4, 1'000);
    for (int image = 0; image < 4; ++image) {
      const bool source = image == 3;
      const std::int64_t submitted = now;
      now += source ? 500 : (image == 0 ? 22'000 : 4'000);
      live.auto_written(source ? pair : pair - 1, pair, submitted, now);
    }
    now += 10'000;  // le GPU attend un slot : rien ne se compte
  }
  const core::FreeInfo info = live.free_info(now);
  const auto [plan, gap] = live.free_plan(now);
  CHECK(gap == 6061);
  // 1 + 22 − 4 ms avant la première image ; 4 ms par image interpolée, la source à part.
  CHECK(info.fixed_us == 19'000);
  CHECK(info.marginal_us == 4'000);
  REQUIRE(plan.fixed_us.has_value());
  CHECK(*plan.fixed_us == std::llround(19'000 * core::FreeRate::kMargin));
  CHECK(plan.step_us == std::llround(4'000 * core::FreeRate::kMargin));
}

}  // namespace kirari::app::play
