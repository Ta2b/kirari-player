#include "kernels/ref/layers.h"

#include <cmath>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "kernels/spec/layers.h"

using namespace kirari::kernels;
using Catch::Matchers::WithinAbs;

namespace {

// Un décor texturé : sa valeur ne dépend que de x (un panoramique horizontal le décale exactement).
float decor(int x) {
  return 0.5F + 0.4F * std::sin(0.3F * static_cast<float>(x));
}

RgbImage panned(int w, int h, int offset) {
  RgbImage img(w, h);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      for (auto& p : img.planes) p.at(x, y) = decor(x - offset);
    }
  }
  return img;
}

LayerGrid full_grid(int cols, int rows, float tile) {
  LayerGrid g{.cols = cols, .rows = rows, .tile_w = tile, .tile_h = tile};
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) g.set(c, r);
  }
  return g;
}

}  // namespace

// Un seul test pour tout le contrat : déplacements exacts, composition d'un panoramique, dessin et garde qui
// gardent l'image de RIFE, plaque à une source.
TEST_CASE("calques : déplacements de caméra et composition de référence", "[layers]") {
  // Caméra : 8 pixels de travail vers la droite, travail 64 × 32 agrandi ×2 : 16 pixels de sortie.
  const Affine camera{8.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  const Affine out_camera = to_output(camera, 64, 32, 128, 64);
  CHECK_THAT(out_camera[0], WithinAbs(16.0, 1e-9));
  CHECK_THAT(out_camera[1], WithinAbs(1.0, 1e-12));
  const auto shifts = layer_shifts(out_camera, 0.5);
  REQUIRE(shifts);
  CHECK_THAT(shifts->a[0], WithinAbs(-8.0, 1e-9));
  CHECK_THAT(shifts->b[0], WithinAbs(8.0, 1e-9));
  // Zoom et rotation : inverse puis composition rendent l'identité ; une partie linéaire écrasée ne s'inverse
  // pas.
  const Affine zoom{3.0, 1.02, 0.01, -2.0, -0.01, 1.02};
  const auto back = inverse(zoom);
  REQUIRE(back);
  const Affine id = compose(zoom, *back);
  for (std::size_t i = 0; i < 6; ++i) CHECK_THAT(id[i], WithinAbs(kIdentityAffine[i], 1e-12));
  CHECK_FALSE(inverse(Affine{0.0, 0.1, 0.0, 0.0, 0.0, 0.1}));
  const Affine zoom_out = to_output(zoom, 64, 32, 128, 64);
  CHECK_THAT(determinant(zoom_out), WithinAbs(determinant(zoom), 1e-9));

  // Panoramique : b est a décalée de 16 pixels ; à t = ½ le décor est a décalée de 8.
  const int w = 128;
  const int h = 64;
  const RgbImage a = panned(w, h, 0);
  const RgbImage b = panned(w, h, 16);
  LayerParams params{.grid = full_grid(8, 4, 16.0F), .count = 2};
  params.sources[0] = {.shift = to_float(shifts->a), .weight = 0.5F};
  params.sources[1] = {.shift = to_float(shifts->b), .weight = 0.5F};
  RgbImage out(w, h, 0.25F);  // l'image de RIFE, fausse partout
  REQUIRE(ref::compose_layers(out, a, b, params));
  for (const int x : {20, 64, 100}) {
    CHECK_THAT(out.planes[1].at(x, 30), WithinAbs(decor(x - 8), 1e-5));
  }
  // Au bord gauche, la source a sort de l'image : b seule rend le décor qui entre.
  CHECK_THAT(out.planes[0].at(3, 30), WithinAbs(decor(3 - 8), 1e-5));

  // Une tuile dessin (colonne 3, ligne 1) : son cœur et la moitié de ses voisines gardent RIFE.
  LayerParams drawing = params;
  drawing.grid = LayerGrid{.cols = 8, .rows = 4, .tile_w = 16.0F, .tile_h = 16.0F};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 8; ++c) {
      if (c != 3 || r != 1) drawing.grid.set(c, r);
    }
  }
  CHECK(ref::layer_mask(drawing.grid, 3 * 16 + 7.5F, 16 + 7.5F) == 0.0F);
  CHECK(ref::layer_mask(drawing.grid, 2 * 16 + 7.5F, 16 + 7.5F) == 1.0F);
  RgbImage kept(w, h, 0.25F);
  REQUIRE(ref::compose_layers(kept, a, b, drawing));
  CHECK(kept.planes[0].at(3 * 16 + 8, 16 + 8) == 0.25F);
  CHECK_THAT(kept.planes[0].at(100, 50), WithinAbs(decor(100 - 8), 1e-5));

  // Garde : là où b ne suit pas la caméra (un éclair blanc), l'image de RIFE reste.
  RgbImage flash = b;
  for (int y = 40; y < 50; ++y) {
    for (int x = 70; x < 90; ++x) {
      for (auto& p : flash.planes) p.at(x, y) = 1.0F;
    }
  }
  RgbImage guarded(w, h, 0.25F);
  REQUIRE(ref::compose_layers(guarded, a, flash, params));
  CHECK(guarded.planes[2].at(72, 45) == 0.25F);

  // Plaque : une source, déplacement nul ; la garde compare à l'image en place.
  LayerParams plate{
      .grid = full_grid(8, 4, 16.0F), .count = 1, .guard_low = kPlateGuardLow, .guard_high = kPlateGuardHigh};
  RgbImage near = a;
  for (auto& p : near.planes) {
    for (float& v : p.data) v += 2.0F / 255.0F;
  }
  REQUIRE(ref::compose_layers(near, a, a, plate));
  CHECK_THAT(near.planes[0].at(64, 32), WithinAbs(decor(64), 1e-6));
  RgbImage far(w, h, 0.0F);  // trop loin de la plaque : rien ne change
  REQUIRE(ref::compose_layers(far, a, a, plate));
  CHECK(far.planes[0].at(64, 32) == 0.0F);
  // Un trait violet resté dans la plaque, sur un ciel bleu de même luma : la garde le voit quand même.
  constexpr float kSkyR = 0.2F;
  constexpr float kSkyG = 0.5F;
  constexpr float kSkyB = 0.9F;
  constexpr float kInkR = 0.6F;
  constexpr float kInkB = 0.9F;
  const float sky_y = 0.2126F * kSkyR + 0.7152F * kSkyG + 0.0722F * kSkyB;
  const float ink_g = (sky_y - 0.2126F * kInkR - 0.0722F * kInkB) / 0.7152F;
  RgbImage ink(w, h, 0.0F);
  ink.planes[0].data.assign(ink.planes[0].data.size(), kInkR);
  ink.planes[1].data.assign(ink.planes[1].data.size(), ink_g);
  ink.planes[2].data.assign(ink.planes[2].data.size(), kInkB);
  RgbImage sky(w, h, 0.0F);
  sky.planes[0].data.assign(sky.planes[0].data.size(), kSkyR);
  sky.planes[1].data.assign(sky.planes[1].data.size(), kSkyG);
  sky.planes[2].data.assign(sky.planes[2].data.size(), kSkyB);
  REQUIRE(ref::compose_layers(sky, ink, ink, plate));
  CHECK(sky.planes[0].at(64, 32) == kSkyR);
  CHECK(sky.planes[1].at(64, 32) == kSkyG);

  // Refus : grille vide, garde vide.
  LayerParams empty = params;
  empty.grid.cols = 0;
  CHECK_FALSE(ref::compose_layers(out, a, b, empty));
  LayerParams flat = params;
  flat.guard_high = flat.guard_low;
  CHECK_FALSE(ref::compose_layers(out, a, b, flat));
}

TEST_CASE("calques : la plaque respecte la couverture fractionnaire de sa grille", "[layers]") {
  const RgbImage key(16, 8, 0.515625F);
  RgbImage out(16, 8, 0.5F);
  LayerParams plate{.grid = full_grid(2, 1, 8.0F),
                    .count = 1,
                    .source_grid = {.cols = 2, .rows = 1, .tile_w = 8.0F, .tile_h = 8.0F},
                    .guard_low = kPlateGuardLow,
                    .guard_high = kPlateGuardHigh};
  plate.source_grid.set(0, 0);
  plate.sources[0].shift[0] = 0.5F;

  REQUIRE(ref::compose_layers(out, key, key, plate));
  CHECK(out.planes[0].at(1, 3) == 0.515625F);
  CHECK(out.planes[0].at(6, 3) == 0.50390625F);  // quart de couverture de la clé, garde ouverte
  CHECK(out.planes[0].at(10, 3) == 0.5F);
}

TEST_CASE("calques et plaque : grillage en panoramique, bruit et dessin protégé", "[layers]") {
  constexpr int w = 128;
  constexpr int h = 64;
  const auto fence = [](int x, int y) {
    // Deux familles de traits diagonaux fins, périodiques ; aucune prédiction de RIFE dans l'oracle.
    const bool line = (x + y + 256) % 16 == 0 || (x - y + 256) % 16 == 0;
    return line ? 0.75F : 0.375F;
  };
  RgbImage a(w, h);
  RgbImage b(w, h);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      for (std::size_t channel = 0; channel < 3; ++channel) {
        a.planes[channel].at(x, y) = fence(x, y);
        b.planes[channel].at(x, y) = fence(x - 4, y) + 1.0F / 256.0F;
      }
    }
  }
  const auto shifts = layer_shifts({4.0, 1.0, 0.0, 0.0, 0.0, 1.0}, 0.5);
  REQUIRE(shifts);
  for (const bool cubic : {false, true}) {
    LayerParams pair{.grid = full_grid(8, 4, 16.0F), .count = 2, .cubic = cubic};
    pair.sources[0] = {.shift = to_float(shifts->a), .weight = 0.5F};
    pair.sources[1] = {.shift = to_float(shifts->b), .weight = 0.5F};
    // La tuile qui porte le dessin doit garder le résultat d'interpolation déjà calculé.
    const int bit = 1 * pair.grid.cols + 3;
    pair.grid.bits[static_cast<std::size_t>(bit / 32)] &= ~(1U << (bit % 32));
    RgbImage out(w, h, 0.125F);
    REQUIRE(ref::compose_layers(out, a, b, pair));
    for (int x = 8; x < 120; ++x)
      CHECK_THAT(out.planes[0].at(x, 48), WithinAbs(fence(x - 2, 48) + 0.5F / 256.0F, 1e-6));
    CHECK(out.planes[0].at(56, 24) == 0.125F);

    LayerParams plate{.grid = pair.grid,
                      .count = 1,
                      .guard_low = kPlateGuardLow,
                      .guard_high = kPlateGuardHigh,
                      .cubic = cubic};
    plate.sources[0].shift[0] = -4.0F;
    out = b;
    REQUIRE(ref::compose_layers(out, a, a, plate));
    for (int x = 4; x < 128; ++x) CHECK_THAT(out.planes[0].at(x, 48), WithinAbs(fence(x - 4, 48), 1e-6));
    // La plaque ne prolonge pas son bord hors du champ ; le dessin reste celui de la source courante.
    CHECK(out.planes[0].at(0, 48) == b.planes[0].at(0, 48));
    CHECK(out.planes[0].at(56, 24) == b.planes[0].at(56, 24));
  }
}

TEST_CASE("calques rigides : acteur au centre ou au bord, contours et déformation gardés", "[layers]") {
  constexpr int w = 256;
  constexpr int h = 128;
  for (const int origin : {0, 64, 192}) {
    for (const float contrast : {0.02F, 0.5F}) {
      for (const bool deformed : {false, true}) {
        INFO("origine " << origin << ", contraste " << contrast << ", déformation " << deformed);
        RgbImage a(w, h, 0.4F);
        RgbImage b(w, h, 0.4F);
        const auto actor = [&](int x) { return 0.4F + contrast + 0.002F * static_cast<float>(x % 8); };
        for (int y = 16; y < 112; ++y) {
          for (int x = origin; x < origin + 64; ++x) {
            for (std::size_t c = 0; c < 3; ++c) {
              a.planes[c].at(x, y) = actor(x - origin);
              if (x + 3 < w) b.planes[c].at(x + 3, y) = actor(x - origin);
            }
          }
        }
        const int probe = origin + 40;
        if (deformed) {
          for (int y = 60; y < 68; ++y) {
            for (int x = probe - 4; x < probe + 8; ++x) {
              for (auto& p : b.planes) p.at(x, y) += 0.25F;
            }
          }
        }
        LayerGrid body{.cols = 16, .rows = 8, .tile_w = 16, .tile_h = 16};
        LayerGrid background = body;
        for (int r = 0; r < 8; ++r) {
          for (int c = 0; c < 16; ++c) {
            if (r >= 2 && r <= 5 && c * 16 >= origin + 19 && (c + 1) * 16 <= origin + 48) body.set(c, r);
            if (r == 0 || r == 7 || (c + 1) * 16 <= origin - 16 || c * 16 >= origin + 83)
              background.set(c, r);
          }
        }
        LayerParams far{.grid = background, .count = 2};
        far.sources[0].weight = far.sources[1].weight = 0.5F;
        LayerParams local{.grid = body, .count = 2};
        local.sources[0] = {.shift = {-1.5F, 0, 0, 0, 0, 0}, .weight = 0.5F};
        local.sources[1] = {.shift = {1.5F, 0, 0, 0, 0, 0}, .weight = 0.5F};
        RgbImage out(w, h, 0.123F);  // sentinelle de la sortie de RIFE, jamais un oracle neuronal
        REQUIRE(ref::compose_layers(out, a, b, far));
        REQUIRE(ref::compose_layers(out, a, b, local));
        // Une seule colonne de tuiles : le pixel entier est à un demi-pixel du centre, opacité 15/16.
        const float rigid = 0.5F * (actor(38) + actor(39));
        const float expected = deformed ? 0.123F : 0.123F + (15.0F / 16.0F) * (rigid - 0.123F);
        CHECK_THAT(out.planes[0].at(probe, 64), WithinAbs(expected, 1e-6));
        CHECK(out.planes[0].at(origin + 1, 64) == 0.123F);   // contour et zone découverte
        CHECK(out.planes[0].at(origin + 62, 64) == 0.123F);  // contour et zone recouverte
        CHECK_THAT(out.planes[0].at(4, 4), WithinAbs(0.4F, 1e-6));
      }
    }
  }
}

TEST_CASE("plaque : affine cumulée, bords impairs et couleur changeante", "[layers]") {
  constexpr int w = 17;
  constexpr int h = 13;
  constexpr double angle = 0.15;
  constexpr double scale = 1.01;
  const double c = scale * std::cos(angle);
  const double s = scale * std::sin(angle);
  const Affine moved{8.0 - 8.0 * c + 6.0 * s + 0.3, c, -s, 6.0 - 8.0 * s - 6.0 * c - 0.2, s, c};
  const auto back = inverse(moved);
  REQUIRE(back);
  const auto shift = plate_shift(moved);
  REQUIRE(shift);
  const auto color = [](double x, double y, std::size_t channel) {
    return static_cast<float>(0.2 + 0.1 * static_cast<double>(channel) + 0.001 * x + 0.002 * y);
  };
  RgbImage key(w, h);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      for (std::size_t channel = 0; channel < 3; ++channel)
        key.planes[channel].at(x, y) = color(x, y, channel);
    }
  }
  for (const bool cubic : {false, true}) {
    RgbImage out(w, h, 0.7F);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const double qx = (*back)[0] + (*back)[1] * x + (*back)[2] * y;
        const double qy = (*back)[3] + (*back)[4] * x + (*back)[5] * y;
        if (qx >= 0 && qx <= w - 1 && qy >= 0 && qy <= h - 1) {
          for (std::size_t channel = 0; channel < 3; ++channel)
            out.planes[channel].at(x, y) = color(qx, qy, channel) + 1.0F / 256.0F;
        }
      }
    }
    const RgbImage before = out;
    LayerParams plate{.grid = full_grid(1, 1, 32),
                      .count = 1,
                      .guard_low = kPlateGuardLow,
                      .guard_high = kPlateGuardHigh,
                      .cubic = cubic};
    plate.sources[0].shift = to_float(*shift);
    // Un effet de couleur indépendant du décor : un canal seul suffit à fermer la garde.
    out.planes[2].at(8, 6) += 0.2F;
    const float effect = out.planes[2].at(8, 6);
    REQUIRE(ref::compose_layers(out, key, key, plate));
    CHECK(out.planes[2].at(8, 6) == effect);
    CHECK(out.planes[0].at(8, 6) == before.planes[0].at(8, 6));
    CHECK(out.planes[1].at(8, 6) == before.planes[1].at(8, 6));
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const double qx = (*back)[0] + (*back)[1] * x + (*back)[2] * y;
        const double qy = (*back)[3] + (*back)[4] * x + (*back)[5] * y;
        if (qx < -0.001 || qx > w - 1.0 + 0.001 || qy < -0.001 || qy > h - 1.0 + 0.001)
          CHECK(out.planes[0].at(x, y) == before.planes[0].at(x, y));
        if (qx >= 2 && qx <= w - 3 && qy >= 2 && qy <= h - 3 && !(x == 8 && y == 6))
          CHECK_THAT(out.planes[0].at(x, y), WithinAbs(color(qx, qy, 0), 1e-6));
      }
    }
  }
}
