// Le grade HDR (méthode « HDR anime ») sur le GPU : point à point, les surfaces gardent leur niveau d'un plan
// à l'autre et leur grain, et rien ne dépend du voisinage ni des images d'avant. Mêmes conditions que
// grade_gpu_test.cpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "grade_gpu_support.h"

namespace kirari::render {

using namespace gpu_test;

namespace {

// Une image dont chaque colonne x est un gris de `nits(x)` (les lignes sont identiques).
template <typename F>
std::vector<std::uint16_t> columns(F nits) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
  for (std::size_t y = 0; y < static_cast<std::size_t>(kSide); ++y) {
    for (std::size_t x = 0; x < static_cast<std::size_t>(kSide); ++x) {
      const double e = std::clamp(nits_to_pq(nits(static_cast<int>(x))), 0.0, 1.0);
      const auto code = static_cast<std::uint16_t>(std::lround(e * 65535.0));
      std::uint16_t* px = &pixels[(y * static_cast<std::size_t>(kSide) + x) * 4];
      px[0] = px[1] = px[2] = code;
      px[3] = 65535;
    }
  }
  return pixels;
}

GradeParams anime_params() {
  GradeParams p;
  p.peak = kPeak;
  p.shadows = 0.0;
  return p;
}

double luma(const Rgb& px) {
  return 0.2627 * px[0] + 0.6780 * px[1] + 0.0593 * px[2];
}

// La teinte d'Oklab (en degrés) d'un pixel BT.2020 linéaire.
double oklab_hue(const Rgb& px) {
  constexpr std::array<std::array<double, 3>, 3> kLms{{{0.6166884418, 0.3601590705, 0.0230432935},
                                                       {0.2651401962, 0.6358564847, 0.0990302336},
                                                       {0.1001506451, 0.2040043234, 0.6963246774}}};
  std::array<double, 3> q{};
  for (std::size_t i = 0; i < 3; ++i)
    q[i] = std::cbrt(kLms[i][0] * px[0] + kLms[i][1] * px[1] + kLms[i][2] * px[2]);
  const double a = 1.9779984951 * q[0] - 2.4285922050 * q[1] + 0.4505937099 * q[2];
  const double b = 0.0259040371 * q[0] + 0.7827717662 * q[1] - 0.8086757660 * q[2];
  return std::atan2(b, a) * 180.0 / 3.14159265358979;
}

}  // namespace

TEST_CASE("HDR anime : une surface garde son niveau et son grain", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  for (const double level : {60.0, 160.0, 190.0}) {
    // Un grain d'un damier de ±3 % de luminance sur une surface uniforme (peau pâle, mur, chemise).
    const auto line =
        graded_rgb(gpu, columns([&](int x) { return level * (x % 2 == 0 ? 1.03 : 0.97); }), anime_params());
    double mean_in = 0.0, mean_out = 0.0, dev_out = 0.0;
    for (int x = 32; x < kSide - 32; ++x) {
      mean_in += level * (x % 2 == 0 ? 1.03 : 0.97);
      mean_out += luma(line[static_cast<std::size_t>(x)]);
    }
    const double n = kSide - 64;
    mean_in /= n;
    mean_out /= n;
    for (int x = 32; x < kSide - 32; ++x)
      dev_out += std::abs(luma(line[static_cast<std::size_t>(x)]) - mean_out);
    dev_out /= n;
    INFO("niveau " << level << " : sortie " << mean_out << " nits");
    // Le relèvement fixe (1,15), sans montée vers les éclats ni décision par pixel.
    CHECK(mean_out == Catch::Approx(1.15 * mean_in).epsilon(0.03));
    // Le grain garde son contraste relatif (3 % de la luminance, à 10 % près).
    CHECK(dev_out / mean_out == Catch::Approx(0.03).epsilon(0.10));
  }
}

// Décembre 2026 : la détection des émetteurs est retirée. Elle prenait des aplats clairs (dents, peaux pâles,
// décors) et le grain pour des lumières, et y posait des plaques et des points blancs. Ces tests tombaient
// tous sur l'ancien grade.
TEST_CASE("HDR anime : un aplat clair isolé sort comme le même aplat partout", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // Un aplat de 195 nits (des dents, un visage pâle) de 48 colonnes sur un fond sombre de 3 nits : l'ancien
  // grade le montait vers les éclats (plus clair que sa zone et près du blanc). Il sort comme 195 nits sur
  // toute l'image.
  const double alone = luma(
      graded_rgb(gpu, columns([](int x) { return x >= 104 && x < 152 ? 195.0 : 3.0; }), anime_params())[128]);
  const double everywhere = luma(graded_rgb(gpu, columns([](int) { return 195.0; }), anime_params())[128]);
  INFO("aplat isolé " << alone << " nits, image entière " << everywhere << " nits");
  CHECK(alone == Catch::Approx(everywhere).epsilon(0.005));
  CHECK(alone == Catch::Approx(1.15 * 195.0).epsilon(0.03));
}

TEST_CASE("HDR anime : le grain d'un blanc ne fait ni point ni plaque", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // Un blanc à 190 nits avec un grain de ±12 % (pseudo-aléatoire, quelques pixels isolés à +25 %) : l'ancien
  // grade en faisait des étincelles. Chaque pixel sort au même rapport que son entrée, quel que soit son
  // voisinage.
  std::vector<std::uint16_t> image(static_cast<std::size_t>(kSide) * kSide * 4);
  std::vector<double> in_nits(static_cast<std::size_t>(kSide));
  std::uint32_t seed = 12345U;
  for (std::size_t y = 0; y < static_cast<std::size_t>(kSide); ++y) {
    for (std::size_t x = 0; x < static_cast<std::size_t>(kSide); ++x) {
      seed = seed * 1664525U + 1013904223U;
      const double u = static_cast<double>(seed >> 8U) / 16777216.0;
      const double nits = 190.0 * (x % 37 == 5 && y % 29 == 7 ? 1.25 : 0.88 + 0.24 * u);
      if (y == static_cast<std::size_t>(kSide / 2)) in_nits[x] = nits;
      const auto code =
          static_cast<std::uint16_t>(std::lround(std::clamp(nits_to_pq(nits), 0.0, 1.0) * 65535.0));
      std::uint16_t* px = &image[(y * static_cast<std::size_t>(kSide) + x) * 4];
      px[0] = px[1] = px[2] = code;
      px[3] = 65535;
    }
  }
  const std::vector<Rgb> line = graded_rgb(gpu, image, anime_params());
  double lo = 1e9, hi = 0.0;
  for (std::size_t x = 0; x < line.size(); ++x) {
    const double ratio = luma(line[x]) / in_nits[x];
    lo = std::min(lo, ratio);
    hi = std::max(hi, ratio);
  }
  // À 2 % près : la sortie est quantifiée vers 10 bits PQ (un code vaut environ 1 % à 200 nits).
  INFO("rapport sortie / entrée de " << lo << " à " << hi);
  CHECK(lo > 1.15 * 0.98);
  CHECK(hi < 1.15 * 1.02);
}

TEST_CASE("HDR anime : une image ne dépend pas de celles d'avant", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // Le grade n'a plus de mémoire : la même image sort pareille après une suite sombre ou une suite claire
  // (l'ancienne mémoire des blocs gardait une lumière allumée d'une image à l'autre).
  const auto frame = columns([](int x) { return x >= 104 && x < 152 ? 170.0 : 20.0; });
  for (int i = 0; i < 4; ++i) graded_codes(gpu, uniform(1.0), anime_params());
  const std::vector<Rgb> after_dark = graded_codes(gpu, frame, anime_params());
  for (int i = 0; i < 4; ++i) graded_codes(gpu, columns([](int) { return 200.0; }), anime_params());
  const std::vector<Rgb> after_bright = graded_codes(gpu, frame, anime_params());
  CHECK(after_dark == after_bright);
}

TEST_CASE("HDR anime vers un écran SDR : le rendu PQ revient au SDR, identique sous le genou",
          "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // Sans relèvement des surfaces ni éclat, l'aller-retour SDR → PQ → SDR rend l'image ; au-dessus du genou
  // (90 % du blanc des surfaces) la courbe compresse, sans jamais dépasser le blanc ni redescendre ; le blanc
  // des surfaces sort à 95 % au moins (P3.60), pas en gris clair.
  GradeParams p = anime_params();
  p.an_lift = 1.0;
  sdr_tonemap(p);
  p.sdr_gamma = 2.2;
  const std::vector<Rgb> out = graded_codes(gpu, sdr_ramp(1.0, 1.0, 1.0), p);
  double last = 0.0;
  for (std::size_t x = 0; x < out.size(); ++x) {
    const double in = (static_cast<double>(x) + 1.0) / kSide;
    INFO("x " << x);
    if (std::pow(in, 2.2) < 0.85) CHECK(out[x][0] == Catch::Approx(in).margin(0.02));
    CHECK(out[x][0] <= 1.0);
    CHECK(out[x][0] >= last - 0.01);
    last = out[x][0];
  }
  CHECK(out.back()[0] >= std::pow(0.95, 1.0 / 2.2) - 0.01);
}

TEST_CASE("HDR anime : le peps (contraste, saturation) se règle, identité à 100 %", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // Une surface sombre (30 nits) et une claire (150 nits) : le contraste écarte les deux autour du pivot.
  const auto grays = columns([](int x) { return x < kSide / 2 ? 30.0 : 150.0; });
  const auto plain = graded_rgb(gpu, grays, anime_params());
  GradeParams punchy = anime_params();
  punchy.an_punch = 0.5;
  const auto lifted = graded_rgb(gpu, grays, punchy);
  const auto dark = static_cast<std::size_t>(kSide / 4);
  const auto bright = static_cast<std::size_t>(3 * kSide / 4);
  CHECK(luma(lifted[dark]) < luma(plain[dark]));
  CHECK(luma(lifted[bright]) > luma(plain[bright]));

  // Une surface colorée : la saturation écarte les canaux de la luminance, sans canal négatif.
  std::vector<std::uint16_t> tinted = columns([](int) { return 80.0; });
  for (std::size_t i = 0; i < tinted.size(); i += 4)
    tinted[i + 2] = static_cast<std::uint16_t>(std::lround(nits_to_pq(40.0) * 65535.0));
  const auto base = graded_rgb(gpu, tinted, anime_params());
  GradeParams vivid = anime_params();
  vivid.an_chroma = 1.5;
  const auto more = graded_rgb(gpu, tinted, vivid);
  const auto mid = static_cast<std::size_t>(kSide / 2);
  CHECK(more[mid][0] - more[mid][2] > 1.2 * (base[mid][0] - base[mid][2]));
  CHECK(more[mid][2] >= 0.0);
  // La luminance ne bouge pas : seule la couleur change.
  CHECK(luma(more[mid]) == Catch::Approx(luma(base[mid])).epsilon(0.02));
}

TEST_CASE("HDR anime : la saturation garde la teinte d'un bleu (Oklab)", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // Un bleu d'anime (ciel, uniforme) : en RVB linéaire, l'écart à la luminance le tournait vers le violet.
  std::vector<std::uint16_t> blue = columns([](int) { return 30.0; });
  const auto code = [](double nits) {
    return static_cast<std::uint16_t>(std::lround(nits_to_pq(nits) * 65535.0));
  };
  for (std::size_t i = 0; i < blue.size(); i += 4) {
    blue[i] = code(20.0);
    blue[i + 2] = code(120.0);
  }
  const auto mid = static_cast<std::size_t>(kSide / 2);
  const double hue = oklab_hue(graded_rgb(gpu, blue, anime_params())[mid]);
  for (const double k : {0.5, 1.5, 2.0}) {
    GradeParams p = anime_params();
    p.an_chroma = k;
    const Rgb out = graded_rgb(gpu, blue, p)[mid];
    INFO("saturation " << k);
    CHECK(std::abs(oklab_hue(out) - hue) < 1.0);
    CHECK(std::min({out[0], out[1], out[2]}) >= 0.0);
  }
}

TEST_CASE("HDR anime : les noirs profonds suivent la série, pas le plan (P3.52)", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const auto dim = columns([](int) { return 2.0; });  // un gris sombre, sous le genou des noirs
  GradeParams night = anime_params();
  night.shadows = 1.0;
  night.fs_series = 1.0;  // série très sombre
  GradeParams none = night;
  none.shadows = 0.0;
  GradeParams day = night;
  day.fs_series = 150.0;  // série très claire
  GradeParams bright_shot = day;
  bright_shot.fs_apl = 150.0;  // un plan clair puis un plan sombre de la même série
  GradeParams dark_shot = day;
  dark_shot.fs_apl = 5.0;
  const auto mid = static_cast<std::size_t>(kSide / 2);
  const double plain = luma(graded_rgb(gpu, dim, none)[mid]);
  CHECK(luma(graded_rgb(gpu, dim, night)[mid]) == Catch::Approx(plain).epsilon(0.01));
  CHECK(luma(graded_rgb(gpu, dim, day)[mid]) < 0.9 * plain);
  CHECK(luma(graded_rgb(gpu, dim, bright_shot)[mid]) ==
        Catch::Approx(luma(graded_rgb(gpu, dim, dark_shot)[mid])).epsilon(0.01));
}

}  // namespace kirari::render
