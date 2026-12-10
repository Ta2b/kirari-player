#include "media/flash_guard.h"

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace {

// Deux secondes d'alternance noir et blanc à `hz` flashs par seconde, à 60 images par seconde ; vrai si le
// plafond a tenu à un moment.
bool limited_at(double hz) {
  kirari::media::FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 120; ++i) {
    const double t = i / 60.0;
    const bool white = static_cast<int>(t * hz * 2.0) % 2 == 1;
    limited = guard.push(i * 16'667, white ? 203.0 : 0.0) || limited;
  }
  return limited;
}

}  // namespace

TEST_CASE("flashs : plafond au-delà de trois par seconde (BT.1702-2, P3.51)", "[flash_guard]") {
  CHECK_FALSE(limited_at(3.0));
  CHECK(limited_at(6.0));
  CHECK(limited_at(10.0));
  // Une variation faible ne compte pas, même rapide.
  kirari::media::FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 120; ++i) limited = guard.push(i * 16'667, i % 2 == 0 ? 100.0 : 110.0) || limited;
  CHECK_FALSE(limited);
}

namespace {

using kirari::media::FlashGuard;
using kirari::media::kFlashZones;

// `lit` zones alternent entre low et high à hz flashs par seconde, les autres restent à low ; 60 i/s.
// Rend l'instant du premier plafond, en microsecondes.
std::optional<std::int64_t> first_limit(FlashGuard& guard, int lit, float low, float high, double hz,
                                        bool starts_high = false) {
  for (int i = 0; i < 180; ++i) {
    const bool on = (static_cast<int>(i / 60.0 * hz * 2.0) % 2 == 1) != starts_high;
    std::array<float, kFlashZones> zones{};
    zones.fill(low);
    for (int z = 0; z < lit; ++z) zones.at(static_cast<std::size_t>(z)) = on ? high : low;
    if (guard.push(i * std::int64_t{16'667}, zones)) return i * std::int64_t{16'667};
  }
  return std::nullopt;
}

}  // namespace

TEST_CASE("flashs : un quart de l'écran, ou d'un champ de 10° (BT.1702, WCAG 2.2)", "[flash_guard]") {
  // Un quart de l'écran de 20 à 60 cd/m², quatre fois par seconde : la moyenne ne bouge que de 10.
  FlashGuard quarter;
  CHECK(first_limit(quarter, 4, 20.0F, 60.0F, 4.0));
  // Une zone sur seize (l'analyse à l'ingestion) couvre plus d'un quart d'un champ de 10° : elle compte.
  FlashGuard one_zone;
  CHECK(first_limit(one_zone, 1, 20.0F, 60.0F, 4.0));
}

namespace {

using kirari::media::FlashCells;
using kirari::media::kFlashCellsH;
using kirari::media::kFlashCellsW;

// Les cases de la pré-analyse (16 × 9) : `lit` alternent entre 0 et 203 cd/m² à 5 flashs par seconde, sur
// 2 s à 48 i/s. Vrai si la séquence est jugée dangereuse.
bool cells_flash(const std::vector<std::pair<int, int>>& lit) {
  FlashGuard guard;
  for (int i = 0; i < 96; ++i) {
    const bool on = static_cast<int>(i / 48.0 * 10.0) % 2 == 1;
    FlashCells cells = kirari::media::flat_cells(kFlashCellsW, kFlashCellsH, 0.0F);
    for (const auto& [x, y] : lit)
      cells.nits.at(static_cast<std::size_t>((y * kFlashCellsW) + x)) = on ? 203.0F : 0.0F;
    if (guard.push(i * std::int64_t{20'833}, cells)) return true;
  }
  return false;
}

}  // namespace

TEST_CASE("flashs : le champ de 10° se cherche partout sur l'écran", "[flash_guard]") {
  using kirari::media::flash_field_cells;
  CHECK(flash_field_cells(kFlashCellsW) == 5);
  CHECK(flash_field_cells(kFlashCellsH) == 3);
  CHECK(flash_field_cells(4) == 1);
  // Un champ de 5 × 3 cases : un quart, c'est 4 cases.
  CHECK_FALSE(cells_flash({{6, 4}, {7, 4}, {8, 4}}));
  CHECK(cells_flash({{6, 4}, {7, 4}, {8, 4}, {7, 5}}));
  CHECK(cells_flash({{12, 6}, {13, 6}, {14, 7}, {15, 8}}));  // dans un coin
  // Quatre cases éparpillées : aucun champ n'en tient un quart.
  CHECK_FALSE(cells_flash({{0, 0}, {15, 0}, {0, 8}, {15, 8}}));
}

TEST_CASE("flashs : le rouge saturé compte à luminance égale (WCAG 2.2, IRIS)", "[flash_guard]") {
  using kirari::media::red_saturation;
  CHECK(red_saturation(0.9F, 0.05F, 0.05F) == Catch::Approx(0.8F * 320.0F));
  CHECK(red_saturation(0.5F, 0.4F, 0.1F) == 0.0F);  // orangé : pas saturé
  CHECK(red_saturation(0.0F, 0.0F, 0.0F) == 0.0F);
  // Rouge et bleu de même luminance qui alternent à 6 Hz sur tout l'écran (le cas de 1997) : la luminance
  // seule ne voit rien, le rouge oui.
  FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 96; ++i) {
    const bool red = static_cast<int>(i / 48.0 * 12.0) % 2 == 1;
    FlashCells cells = kirari::media::flat_cells(kFlashCellsW, kFlashCellsH, 40.0F);
    cells.red.assign(cells.nits.size(), red ? red_saturation(0.9F, 0.0F, 0.0F) : 0.0F);
    limited = guard.push(i * std::int64_t{20'833}, cells) || limited;
  }
  CHECK(limited);
  FlashGuard grey;
  bool grey_limited = false;
  for (int i = 0; i < 96; ++i)
    grey_limited =
        grey.push(i * std::int64_t{20'833}, kirari::media::flat_cells(16, 9, 40.0F)) || grey_limited;
  CHECK_FALSE(grey_limited);
}

TEST_CASE("flashs : une séquence longue sous trois flashs par seconde (BT.1702, IRIS)", "[flash_guard]") {
  // 2,5 flashs par seconde (cinq transitions par seconde) : jamais plus de trois dans une seconde, mais
  // dangereux passé quatre secondes sur cinq.
  const auto first_at = [](double seconds) -> std::optional<std::int64_t> {
    FlashGuard guard;
    const int frames = static_cast<int>(seconds * 48.0);
    for (int i = 0; i < frames; ++i) {
      const bool on = static_cast<int>(i / 48.0 * 5.0) % 2 == 1;
      if (guard.push(i * std::int64_t{20'833}, on ? 203.0 : 0.0)) return i * std::int64_t{20'833};
    }
    return std::nullopt;
  };
  CHECK_FALSE(first_at(3.5));
  const auto at = first_at(8.0);
  REQUIRE(at);
  CHECK(*at >= 4'000'000);
  CHECK(*at <= 5'200'000);
}

TEST_CASE("flashs : au-dessus de 160 cd/m², le contraste de Michelson (BT.1702-3)", "[flash_guard]") {
  using kirari::media::flash_step;
  // Les deux règles se rejoignent à 160 : 160 → 180 est un contraste de 1/17 (note 6), et 20 cd/m².
  CHECK(flash_step(159.0, 179.0));
  CHECK_FALSE(flash_step(159.0, 178.0));
  CHECK(flash_step(160.0, 180.0));
  CHECK_FALSE(flash_step(160.0, 179.0));
  CHECK(flash_step(1000.0, 1125.0));  // 125 / 2125 = 1/17
  CHECK_FALSE(flash_step(1000.0, 1120.0));
  // 170 ↔ 200 cd/m² : Michelson 0,081, un flash en HDR.
  FlashGuard bright;
  CHECK(first_limit(bright, 16, 170.0F, 200.0F, 6.0));
  FlashGuard faint;
  CHECK_FALSE(first_limit(faint, 16, 170.0F, 180.0F, 6.0));
  // Une source de 50 ↔ 100 cd/m² que le grade porte à 170 ↔ 340 : le flash reste vu (le défaut d'avant :
  // les deux images au-dessus de 160 cd/m², plus rien ne comptait).
  FlashGuard graded;
  graded.set_gain(3.4);
  CHECK(first_limit(graded, 16, 50.0F, 100.0F, 6.0));
}

TEST_CASE("flashs : la lumière jugée est celle que le grade montre", "[flash_guard]") {
  // 8 cd/m² de variation dans la source : rien sans grade, un flash quand le grade la porte à 20.
  FlashGuard plain;
  CHECK_FALSE(first_limit(plain, 16, 20.0F, 28.0F, 5.0));
  FlashGuard graded;
  graded.set_gain(2.5);
  CHECK(first_limit(graded, 16, 20.0F, 28.0F, 5.0));
  graded.reset();  // le gain survit à un saut
  CHECK(first_limit(graded, 16, 20.0F, 28.0F, 5.0));
}

TEST_CASE("flashs : la première variation compte, montée ou descente (A42-17)", "[flash_guard]") {
  // À 4 Hz, une transition tous les huitièmes de seconde : la septième à 875 ms, d'où qu'on parte (le départ
  // sur le noir attendait 1 000 ms, sa première montée n'étant pas comptée).
  for (const bool starts_high : {false, true}) {
    CAPTURE(starts_high);
    FlashGuard guard;
    const auto at = first_limit(guard, 16, 0.0F, 203.0F, 4.0, starts_high);
    REQUIRE(at);
    CHECK(*at <= 900'000);  // 875 ms, à une image près
    // Le début de la séquence : sa première transition, que la pré-analyse marque dans la chronologie.
    REQUIRE(guard.danger_from());
    CHECK(*guard.danger_from() <= 140'000);
    CHECK(guard.limited_until() == *at + kirari::media::kFlashHoldUs);
  }
  FlashGuard slow;
  CHECK_FALSE(first_limit(slow, 16, 0.0F, 203.0F, 3.0));
}

TEST_CASE("flashs : une analyse perdue pendant une suite de variations compte (A42-18)", "[flash_guard]") {
  // 3 Hz : six transitions par seconde, sous le seuil. Une image perdue au milieu peut en cacher deux.
  FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 120; ++i) {
    const std::int64_t pts = i * std::int64_t{16'667};
    if (i == 75) {  // six transitions dans la seconde qui précède
      limited = guard.missed(pts) || limited;
      continue;
    }
    limited = guard.push(pts, static_cast<int>(i / 60.0 * 6.0) % 2 == 1 ? 203.0 : 0.0) || limited;
  }
  CHECK(limited);
  // Hors de toute variation, une image perdue ne déclenche rien.
  FlashGuard calm;
  for (int i = 0; i < 60; ++i) CHECK_FALSE(calm.missed(i * std::int64_t{16'667}));
}

TEST_CASE("flashs : une image fixe ne se plafonne pas quand des analyses manquent", "[flash_guard]") {
  // Le début d'une vidéo (noir puis une mire fixe : une transition), puis une analyse sur deux perdue, comme
  // sous un GPU chargé. Chaque image perdue comptait pour une transition : le grade se plafonnait à 250 nits.
  FlashGuard guard;
  guard.set_gain(3.4);
  bool limited = false;
  for (int i = 0; i < 96; ++i) {
    const std::int64_t pts = i * std::int64_t{41'708};
    if (i > 1 && i % 2 == 0) {
      limited = guard.missed(pts) || limited;
      continue;
    }
    limited = guard.push(pts, i == 0 ? 0.0 : 120.0) || limited;
  }
  CHECK_FALSE(limited);
  // Une suite d'images perdues sans analyse du tout : rien non plus.
  FlashGuard lost;
  lost.push(0, 0.0);
  lost.push(41'708, 120.0);
  for (int i = 2; i < 48; ++i) CHECK_FALSE(lost.missed(i * std::int64_t{41'708}));
}
