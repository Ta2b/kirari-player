#include "media/flash_dimmer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "kernels/spec/frame_stats.h"
#include "media/flash_cells.h"
#include "media/flash_guard.h"

namespace {

using kirari::media::FlashCells;
using kirari::media::FlashDim;
using kirari::media::FlashDimmer;
using kirari::media::FlashGuard;

constexpr std::int64_t kFrameUs = 41'708;  // 23,976 i/s

// Une vidéo de `frames` images : la moitié gauche de l'écran (cases 0 à 7) alterne entre 0 et 400 cd/m² à
// `transitions` transitions par seconde (6 flashs pour 12) de flash_from à flash_to (en images), le reste est
// un décor fixe à 300 cd/m². Le limiteur et l'atténuation de la pré-analyse la lisent comme la chronologie le
// ferait ; rend les gains par image.
std::map<std::int64_t, FlashDim> run(int frames, int flash_from, int flash_to, std::int64_t delay_us,
                                     double transitions = 12.0, const std::vector<int>& cuts = {}) {
  FlashGuard guard;
  FlashDimmer dimmer(delay_us);
  std::map<std::int64_t, FlashDim> out;
  const auto keep = [&] {
    for (FlashDim& dim : dimmer.take()) out[dim.pts_us] = dim;
  };
  for (int i = 0; i < frames; ++i) {
    const std::int64_t pts = i * kFrameUs;
    FlashCells cells =
        kirari::media::flat_cells(kirari::media::kFlashCellsW, kirari::media::kFlashCellsH, 300.0F);
    const bool flashing = i >= flash_from && i < flash_to;
    const bool on = flashing && static_cast<int>((i - flash_from) * kFrameUs / 1e6 * transitions) % 2 == 0;
    for (int y = 0; y < cells.h; ++y) {
      for (int x = 0; x < 8; ++x)
        cells.nits.at(static_cast<std::size_t>((y * cells.w) + x)) = on ? 400.0F : 0.0F;
    }
    const bool danger = guard.push(pts, cells);
    dimmer.push(pts, cells, danger ? guard.danger_from() : std::nullopt, guard.limited_until());
    if (std::ranges::contains(cuts, i)) dimmer.cut(pts);
    keep();
  }
  dimmer.finish();
  keep();
  return out;
}

float gain_at(const FlashDim& dim, int x, int y) {
  return dim.gains.at(static_cast<std::size_t>((y * dim.w) + x));
}

}  // namespace

TEST_CASE("atténuation : toute l'image baisse du même gain, plafonnée au-dessus du bas de la séquence",
          "[flash_dimmer]") {
  // 3 s de flashs au milieu de 8 s.
  const auto dims = run(192, 72, 144, kirari::media::kDimDelayUs);
  REQUIRE_FALSE(dims.empty());
  // Au milieu de la séquence, une image claire : sa moyenne de 350 cd/m² (la moitié à 400, le décor à 300).
  // L'écart de 200 cd/m² demande plus que le gain de scène le plus bas : le plafond, le bas de la séquence
  // (150) fois ce gain, plus 10. Une seule case : tout l'écran.
  const std::int64_t middle = 100 * kFrameUs;
  const auto found = std::ranges::find_if(
      dims, [&](const auto& kv) { return kv.first >= middle && gain_at(kv.second, 0, 0) < 0.9F; });
  REQUIRE(found != dims.end());
  CHECK(found->second.w == 1);
  CHECK(found->second.h == 1);
  CHECK(gain_at(found->second, 0, 0) ==
        Catch::Approx(((kirari::media::kDimSceneFloor * 150.0) + 10.0) / 350.0).margin(0.01));
  // Avant et après : rien (rampes comprises).
  CHECK(dims.begin()->first >= 72 * kFrameUs - kirari::media::kDimLeadUs - kFrameUs);
  CHECK(dims.rbegin()->first <= 144 * kFrameUs + kirari::media::kFlashHoldUs + kirari::media::kDimReleaseUs);
}

TEST_CASE("atténuation : la pré-analyse part avant le premier flash, l'ingestion après", "[flash_dimmer]") {
  // Avec l'avance de la pré-analyse, la première image claire de la séquence est déjà atténuée.
  const auto ahead = run(192, 72, 144, kirari::media::kDimDelayUs);
  REQUIRE(ahead.contains(72 * kFrameUs));
  CHECK(gain_at(ahead.at(72 * kFrameUs), 0, 0) < 0.6F);
  // Sans avance, l'atténuation attend la détection (sept transitions) : la première image passe.
  const auto live = run(192, 72, 144, 0);
  CHECK_FALSE(live.contains(72 * kFrameUs));
  REQUIRE_FALSE(live.empty());
  CHECK(live.begin()->first > 72 * kFrameUs);
}

TEST_CASE("atténuation : une séquence longue est atténuée dès son début (BT.1702, IRIS)", "[flash_dimmer]") {
  // 2,5 flashs par seconde (5 transitions) pendant 7 s : sous la règle des trois flashs, dangereuse par sa
  // durée. Elle n'est reconnue qu'après quatre secondes ; la pré-analyse attend jusque-là avant de rendre ses
  // images, et la première image claire est déjà atténuée.
  const auto dims = run(240, 24, 192, kirari::media::kDimDelayUs, 5.0);
  REQUIRE(dims.contains(24 * kFrameUs));
  CHECK(gain_at(dims.at(24 * kFrameUs), 0, 0) < 0.6F);
}

TEST_CASE("atténuation : deux rafales proches, un seul gain, sans remontée au milieu", "[flash_dimmer]") {
  // Deux rafales de 2 s à 6 flashs par seconde, séparées de 1,5 s de décor clair : une seule séquence. Le
  // décor de la pause reste sous le plafond posé par la première rafale, et le gain ne remonte jamais.
  FlashGuard guard;
  FlashDimmer dimmer(kirari::media::kDimDelayUs);
  std::map<std::int64_t, FlashDim> out;
  const auto burst = [](int i) { return (i >= 24 && i < 72) || (i >= 108 && i < 156); };
  for (int i = 0; i < 240; ++i) {
    const std::int64_t pts = i * kFrameUs;
    const bool on = burst(i) ? static_cast<int>(i * kFrameUs / 1e6 * 12.0) % 2 == 0 : (i >= 72 && i < 108);
    const FlashCells cells = kirari::media::flat_cells(kirari::media::kFlashCellsW,
                                                       kirari::media::kFlashCellsH, on ? 200.0F : 5.0F);
    const bool danger = guard.push(pts, cells);
    dimmer.push(pts, cells, danger ? guard.danger_from() : std::nullopt, guard.limited_until());
    for (FlashDim& dim : dimmer.take()) out[dim.pts_us] = dim;
  }
  dimmer.finish();
  for (FlashDim& dim : dimmer.take()) out[dim.pts_us] = dim;
  // Le décor clair de la pause est atténué comme les flashs : 200 cd/m² ramenés au plafond, le bas (5) fois
  // le gain de scène, plus 10.
  const double ceiling = (kirari::media::kDimSceneFloor * 5.0) + 10.0;
  for (int i = 80; i < 100; ++i) {
    REQUIRE(out.contains(i * kFrameUs));
    CHECK(gain_at(out.at(i * kFrameUs), 0, 0) == Catch::Approx(ceiling / 200.0).margin(0.01));
  }
  // Toutes les images des deux rafales et de la pause, sombres comprises : sous le gain de scène, aucune
  // remontée.
  for (int i = 40; i < 150; ++i) {
    REQUIRE(out.contains(i * kFrameUs));
    CHECK(gain_at(out.at(i * kFrameUs), 0, 0) <= kirari::media::kDimSceneFloor + 0.001);
  }
}

TEST_CASE("atténuation : la scène entière, de la coupe d'avant à celle d'après", "[flash_dimmer]") {
  // Flashs de l'image 72 à 144 ; coupes aux images 60 (0,5 s avant) et 200 (2,3 s après la fin de la
  // séquence) : tout le plan est atténué, sans rampe, et rien autour.
  const auto dims = run(260, 72, 144, kirari::media::kDimDelayUs, 12.0, {60, 200});
  CHECK_FALSE(dims.contains(59 * kFrameUs));
  CHECK_FALSE(dims.contains(200 * kFrameUs));
  for (int i = 60; i < 200; ++i) {
    REQUIRE(dims.contains(i * kFrameUs));
    CHECK(gain_at(dims.at(i * kFrameUs), 0, 0) <= kirari::media::kDimSceneFloor + 0.001);
  }
}

TEST_CASE("atténuation : rien sans séquence dangereuse", "[flash_dimmer]") {
  // Un seul flash (une explosion) : la séquence n'est pas dangereuse, l'image ne change pas.
  CHECK(run(192, 72, 76, kirari::media::kDimDelayUs).empty());
}

TEST_CASE("atténuation : une image intermédiaire prend le plus bas de ses deux sources", "[flash_dimmer]") {
  using kirari::media::dim_in;
  const std::vector<FlashDim> dims{{.pts_us = 0, .w = 2, .h = 1, .gains = {0.5F, 1.0F}},
                                   {.pts_us = 41'708, .w = 2, .h = 1, .gains = {0.8F, 0.2F}},
                                   {.pts_us = 500'000, .w = 2, .h = 1, .gains = {0.1F, 0.1F}}};
  const auto mid = dim_in(dims, 20'000);
  REQUIRE(mid);
  CHECK(mid->gains == std::vector<float>{0.5F, 0.2F});
  REQUIRE(dim_in(dims, 41'708));
  CHECK(dim_in(dims, 41'708)->gains == std::vector<float>{0.8F, 0.2F});
  // Entre deux sources éloignées (une source non atténuée entre elles), ou hors de la liste : rien.
  CHECK_FALSE(dim_in(dims, 200'000));
  CHECK_FALSE(dim_in(dims, -1));
  CHECK_FALSE(dim_in(dims, 600'000));
}

TEST_CASE("atténuation : les cases se mesurent en lumière, pas en code", "[flash_dimmer]") {
  namespace fs = kirari::kernels::frame_stats;
  constexpr std::size_t kPoints = static_cast<std::size_t>(fs::kGridW) * fs::kGridH;
  // La case (0, 0) à moitié blanche, à moitié noire ; le reste gris à mi-code.
  std::vector<float> r(kPoints, 0.5F);
  for (int gy = 0; gy < 8; ++gy) {
    for (int gx = 0; gx < 8; ++gx)
      r.at(static_cast<std::size_t>((gy * fs::kGridW) + gx)) = gx < 4 ? 1.0F : 0.0F;
  }
  const std::vector<float>& g = r;
  const std::vector<float>& b = r;
  const FlashCells cells =
      kirari::media::flash_cells_of(r, g, b, kirari::kernels::FrameTransfer::Sdr, 100.0F);
  REQUIRE(cells.w == kirari::media::kFlashCellsW);
  REQUIRE(cells.has_red());
  // La lumière de la case à moitié blanche est la moitié du blanc, bien plus que celle du code moyen 0,5 sous
  // la courbe sRGB d'IRIS (0,214), le gris des autres cases ; en cd/m², le blanc SDR à 203.
  const double grey = std::pow((0.5 + 0.055) / 1.055, 2.4);
  CHECK(cells.nits.at(0) / cells.nits.at(1) == Catch::Approx(0.5 / grey).epsilon(0.01));
  CHECK(cells.nits.at(0) == Catch::Approx(0.5 * 203.0).epsilon(0.01));
}
