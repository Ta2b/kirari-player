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

TEST_CASE("flashs : un quart de l'écran (BT.1702, IRIS)", "[flash_guard]") {
  // Un quart de l'écran du noir au blanc, quatre fois par seconde : la moyenne bouge de 50 cd/m².
  FlashGuard quarter;
  CHECK(first_limit(quarter, 4, 0.0F, 203.0F, 4.0));
  // Trois zones sur seize : sous le quart, rien.
  FlashGuard three;
  CHECK_FALSE(first_limit(three, 3, 0.0F, 203.0F, 4.0));
  // Un quart de l'écran de 20 à 60 cd/m² : la moyenne ne bouge que de 10, sous le seuil d'IRIS.
  FlashGuard faint;
  CHECK_FALSE(first_limit(faint, 4, 20.0F, 60.0F, 4.0));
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

TEST_CASE("flashs : un objet clair qui bouge n'est pas un flash", "[flash_guard]") {
  // Un quart de l'écran ne flashe qu'à 36 cases sur 144 ; un objet de 3 × 3 cases n'y arrive pas, même en
  // clignotant. Le mouvement d'un objet clair sur un fond sombre (une case s'allume devant, une s'éteint
  // derrière) passait pour un flash sous la règle du champ de 10°.
  CHECK_FALSE(cells_flash({{6, 3}, {7, 3}, {8, 3}, {6, 4}, {7, 4}, {8, 4}, {6, 5}, {7, 5}, {8, 5}}));
  std::vector<std::pair<int, int>> quarter;
  for (int y = 0; y < 9; ++y) {
    for (int x = 0; x < 4; ++x) quarter.emplace_back(x, y);
  }
  CHECK(cells_flash(quarter));
  // Une balle claire de 2 × 2 cases qui traverse l'écran, une case par image.
  FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 96; ++i) {
    FlashCells cells = kirari::media::flat_cells(kFlashCellsW, kFlashCellsH, 10.0F);
    const int x = i % (kFlashCellsW - 1);
    for (int dy = 0; dy < 2; ++dy) {
      for (int dx = 0; dx < 2; ++dx)
        cells.nits.at(static_cast<std::size_t>(((3 + dy) * kFlashCellsW) + x + dx)) = 203.0F;
    }
    limited = guard.push(i * std::int64_t{20'833}, cells) || limited;
  }
  CHECK_FALSE(limited);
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

TEST_CASE("flashs : sous 160 cd/m² seulement, comme IRIS (BT.1702)", "[flash_guard]") {
  // L'image sombre à 160 cd/m² ou plus : pas un flash, quel que soit l'écart (IRIS : 0,8 du blanc).
  FlashGuard dark;
  CHECK(first_limit(dark, 16, 130.0F, 400.0F, 6.0));
  FlashGuard bright;
  CHECK_FALSE(first_limit(bright, 16, 170.0F, 400.0F, 6.0));
  // 8 cd/m² de variation : rien, même rapide.
  FlashGuard faint;
  CHECK_FALSE(first_limit(faint, 16, 20.0F, 28.0F, 5.0));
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
  // sous un GPU chargé. Chaque image perdue comptait pour une transition.
  FlashGuard guard;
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
