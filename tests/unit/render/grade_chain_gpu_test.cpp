// La chaîne complète du grade HDR sur le GPU (audit A41-11) : la passe anime, la pile de LUT livrée et la
// dernière passe. Les niveaux écrits ici sont ceux de docs/hdr-anime.md : le blanc d'avant la
// 0.11 (décision du 11/11/2026), les noirs de la décision 17 du 09/11/2026.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "grade_chain_support.h"

namespace kirari::render {

using namespace gpu_test;

namespace {

// Un aplat clair de 48 colonnes (195 nits par défaut) sur un fond sombre (3 nits) : ce que l'ancienne passe
// anime prenait pour un émetteur.
std::vector<std::uint16_t> halo(double lit = 195.0) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
  for (std::size_t y = 0; y < static_cast<std::size_t>(kSide); ++y) {
    for (std::size_t x = 0; x < static_cast<std::size_t>(kSide); ++x) {
      const double nits = x >= 104 && x < 152 ? lit : 3.0;
      const auto code = static_cast<std::uint16_t>(std::lround(nits_to_pq(nits) * 65535.0));
      std::uint16_t* px = &pixels[(y * static_cast<std::size_t>(kSide) + x) * 4];
      px[0] = px[1] = px[2] = code;
      px[3] = 65535;
    }
  }
  return pixels;
}

}  // namespace

// La mesure du chantier C06, avant et après : `kirari_render_tests "[.mesure]"` écrit la courbe neutre de la
// chaîne, à lire en nits affichés.
TEST_CASE("mesure : courbe neutre de la chaîne HDR", "[.mesure][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  for (const double peak : {400.0, 1000.0, 2000.0}) {
    set_player_output(gpu, stack, peak);
    const GradeParams params = player_params(peak);
    std::printf("pic %.0f nits\n  code RVB | avant le grade | à l'écran\n", peak);
    for (const double code : {0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 160.0,
                              192.0, 224.0, 255.0})
      std::printf("  %8.0f | %14.3f | %9.3f\n", code, sdr_code_nits(code),
                  chain_level(gpu, sdr_code_nits(code), params));
  }
}

}  // namespace kirari::render

namespace kirari::render {

using namespace gpu_test;
using Catch::Approx;

TEST_CASE("chaîne HDR : blanc des surfaces vers 70 % du pic, gris moyen inchangé", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  for (const auto& [peak, expected] : {std::pair{400.0, 320.0}, {1000.0, 690.0}, {2000.0, 1304.0}}) {
    set_player_output(gpu, stack, peak);
    const GradeParams params = player_params(peak);
    const double white = chain_level(gpu, sdr_code_nits(255.0), params);
    const double grey = chain_level(gpu, sdr_code_nits(128.0), params);
    INFO("pic " << peak << " : blanc " << white << " nits, RVB 128 à " << grey << " nits");
    // La 0.11.0-rc.1 le posait à la moitié du pic (278, 496 et 992 nits).
    CHECK(white == Approx(expected).epsilon(0.03));
    CHECK(grey > 41.0);
    CHECK(grey < 47.0);
    // Ce que la dernière passe annonce est ce qu'elle rend (MaxFALL, A41-02).
    REQUIRE(gpu.grade->output());
    CHECK(gpu.grade->output()->white == Approx(white).epsilon(0.02));
    // Le curseur « Blanc des surfaces », en part du pic : plus bas et plus haut que la pile, à l'écran aussi.
    if (peak < 1000.0) continue;
    for (const double level : {0.5, 0.9}) {
      GradeParams moved = params;
      moved.white_level = level;
      const double reached = chain_level(gpu, sdr_code_nits(255.0), moved);
      INFO("blanc des surfaces à " << level << " du pic : " << reached << " nits");
      CHECK(reached == Approx(level * peak).epsilon(0.03));
      CHECK(gpu.grade->output()->white == Approx(reached).epsilon(0.02));
    }
  }
  gpu.grade->set_kwin_match(std::nullopt);
}

// Les curseurs « LUT contrast intensity » et « LUT highlight intensity » changent le nombre de LUT de la pile
// : le lecteur pose une nouvelle pile (set_looks, un nouveau hook) puis ses intensités. Sous la 0.11.0-rc.1,
// la dernière passe ramenait le blanc à la même cible quelle que soit la pile : les curseurs ne changeaient
// plus rien aux surfaces claires.
TEST_CASE("chaîne HDR : les curseurs de la pile agissent en direct, même quand le nombre de LUT change",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const auto white_with = [&](int contrast, int highlight) {
    const Pile pile(contrast, highlight);
    set_player_output(gpu, pile, 1000.0);
    GradeParams params = player_params(1000.0);
    params.look_mixes = pile.mixes;
    return chain_level(gpu, sdr_code_nits(255.0), params);
  };
  const double base = white_with(0, 0);
  const double more_contrast = white_with(100, 0);  // 18 LUT
  const double no_contrast = white_with(-100, 0);   // 4 LUT
  const double more_highlight = white_with(0, 100);
  const double no_highlight = white_with(0, -100);
  const double again = white_with(0, 0);  // de retour aux 11 LUT
  INFO("blanc " << base << " ; contraste 100 " << more_contrast << ", -100 " << no_contrast
                << " ; éclats 100 " << more_highlight << ", -100 " << no_highlight);
  CHECK(more_contrast > 1.1 * base);
  CHECK(no_contrast < 0.85 * base);
  CHECK(more_highlight > 1.1 * base);
  CHECK(no_highlight < 0.85 * base);
  CHECK(again == Approx(base).epsilon(0.005));
  gpu.grade->set_kwin_match(std::nullopt);
}

TEST_CASE("chaîne HDR : la pile de 19 emplacements rend l'image de la pile serrée, octet pour octet",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const auto image = [&](const Pile& pile, const std::vector<std::uint16_t>& source) {
    set_player_output(gpu, pile, 1000.0);
    GradeParams params = player_params(1000.0);
    params.look_mixes = pile.mixes;
    return graded_image(gpu, source, params);
  };
  for (const auto& [contrast, highlight] : {std::pair{0, 0}, std::pair{45, -30}, std::pair{-100, 100}}) {
    CAPTURE(contrast, highlight);
    for (const auto& source : {ramp(400.0, 0.6, 0.3), ramp(250.0, 0.9, 1.1)}) {
      const Pile tight(contrast, highlight);
      const Pile fixed(contrast, highlight, true);
      CHECK(image(tight, source) == image(fixed, source));
    }
  }
  gpu.grade->set_kwin_match(std::nullopt);
}

TEST_CASE("chaîne HDR : le shader et son double en C++ rendent la même courbe neutre",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  set_player_output(gpu, stack, 1000.0);
  const GradeParams params = player_params(1000.0);
  gpu.grade->set_params(params);  // la dernière passe se règle sur les paramètres posés
  REQUIRE(gpu.grade->output());
  const OutputTune tune = *gpu.grade->output();
  const LookToe toe = look_toe(203.0 * kAnimeLift);
  for (const double code : {8.0, 16.0, 24.0, 32.0, 40.0, 64.0, 128.0, 192.0, 255.0}) {
    const double lifted = sdr_code_nits(code) * kAnimeLift;
    const double model = compress_neutral(look_neutral(stack.chain(), toe, lifted), 203.0, tune.curve_peak);
    const double shader = chain_level(gpu, sdr_code_nits(code), params);
    INFO("code " << code << " : shader " << shader << " nits, modèle " << model << " nits");
    CHECK(shader == Approx(model).epsilon(0.03).margin(0.005));
  }
  gpu.grade->set_kwin_match(std::nullopt);
}

TEST_CASE("chaîne HDR : vrai noir sous RVB 4, nuits gardées au-dessus (décision 17)",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  set_player_output(gpu, stack, 1000.0);
  const GradeParams params = player_params(1000.0);
  CHECK(chain_level(gpu, sdr_code_nits(0.0), params) == 0.0);
  CHECK(chain_level(gpu, sdr_code_nits(4.0), params) < 1e-3);
  // RVB 16 sortait à 0,02 nit, RVB 32 à 0,74 nit.
  const double night16 = chain_level(gpu, sdr_code_nits(16.0), params);
  const double night32 = chain_level(gpu, sdr_code_nits(32.0), params);
  INFO("RVB 16 : " << night16 << " nit, RVB 32 : " << night32 << " nit");
  CHECK(night16 > 0.10);
  CHECK(night16 < sdr_code_nits(16.0) * kAnimeLift);
  CHECK(night32 > 1.0);
  CHECK(night32 < sdr_code_nits(32.0) * kAnimeLift);
  double before = 0.0;
  for (double code = 6.0; code <= 64.0; code += 2.0) {
    const double now = chain_level(gpu, sdr_code_nits(code), params);
    INFO("code " << code << " : " << now << " nit");
    CHECK(now > before);
    before = now;
  }
  gpu.grade->set_kwin_match(std::nullopt);
}

// L'expansion de gamut anime (anime-hdr-black.hook, ajk_gamut) : une couleur vive sort du BT.709 vers le P3,
// à luminance égale ; un gris et un ton de peau ne bougent pas.
TEST_CASE("chaîne HDR : couleurs étendues, le vif vers le P3, gris et peau gardés, luminance gardée",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  set_player_output(gpu, stack, 1000.0);
  const GradeParams plain = player_params(1000.0);
  GradeParams wide = plain;
  wide.an_gamut = 1.0;
  const auto luma = [](const Rgb& px) { return (0.2627 * px[0]) + (0.6780 * px[1]) + (0.0593 * px[2]); };
  // Le plus petit canal en BT.709 : négatif hors du BT.709.
  const auto low709 = [](const Rgb& px) {
    return std::min({(1.6604910 * px[0]) - (0.5876411 * px[1]) - (0.0728499 * px[2]),
                     (-0.1245505 * px[0]) + (1.1328999 * px[1]) - (0.0083494 * px[2]),
                     (-0.0181508 * px[0]) - (0.1005789 * px[1]) + (1.1187297 * px[2])});
  };
  struct Ramp {
    const char* name;
    double green, blue;
    bool moves;
  };
  for (const Ramp& ramp : {Ramp{"rouge vif", 0.15, 0.10, true}, Ramp{"gris", 1.0, 1.0, false},
                           Ramp{"peau", 0.78, 0.62, false}}) {
    const std::vector<std::uint16_t> source = pq_of_sdr_ramp(0.9, ramp.green, ramp.blue);
    const std::vector<Rgb> before = graded_rgb(gpu, source, plain);
    const std::vector<Rgb> after = graded_rgb(gpu, source, wide);
    const std::size_t x = (kSide * 3) / 4;
    INFO(ramp.name << " : rgb " << before[x][0] << " " << before[x][1] << " " << before[x][2] << " ; "
                   << luma(before[x]) << " -> " << luma(after[x]) << " nits, bas BT.709 " << low709(before[x])
                   << " -> " << low709(after[x]));
    CHECK(luma(after[x]) == Approx(luma(before[x])).epsilon(0.02));
    if (ramp.moves) {
      CHECK(low709(after[x]) < low709(before[x]) - 1.0);
    } else {
      for (std::size_t c = 0; c < 3; ++c)
        CHECK(after[x][c] == Approx(before[x][c]).epsilon(0.02).margin(0.5));
    }
  }
}

// Un aplat bleu posé sur la frontière du BT.709 (la pile y pousse les bleus) : de part et d'autre,
// l'expansion est la même. Elle sautait les couleurs déjà hors du BT.709, et le grain d'un aplat bleu faisait
// des plaques.
TEST_CASE("chaîne HDR : couleurs étendues, continues à la frontière du BT.709", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  REQUIRE(gpu.grade->set_looks(std::array<const CubeLut*, kLookSlots>{}));
  gpu.grade->set_kwin_match(Grade::KwinMatch{.reference = 203.0, .peak = 1000.0});
  GradeParams wide = player_params(1000.0);
  wide.look_mixes.fill(0.0);
  wide.an_gamut = 1.0;
  // Un bleu BT.709 (R, G, B) en nits, passé en BT.2020 puis en PQ : R de -0,4 à +0,4 nit autour de 0.
  const auto sky = [](double red) {
    const std::array<double, 3> lin{red, 60.0, 200.0};
    std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
    const std::array<double, 4> rgba{
        nits_to_pq((0.6274040 * lin[0]) + (0.3292820 * lin[1]) + (0.0433136 * lin[2])),
        nits_to_pq((0.0690970 * lin[0]) + (0.9195400 * lin[1]) + (0.0113612 * lin[2])),
        nits_to_pq((0.0163916 * lin[0]) + (0.0880132 * lin[1]) + (0.8955950 * lin[2])), 1.0};
    for (std::size_t i = 0; i < pixels.size(); i += 4)
      for (std::size_t c = 0; c < 4; ++c)
        pixels[i + c] = static_cast<std::uint16_t>(std::lround(rgba[c] * 65535.0));
    return pixels;
  };
  const std::vector<Rgb> inside = graded_rgb(gpu, sky(0.4), wide);
  const std::vector<Rgb> outside = graded_rgb(gpu, sky(-0.4), wide);
  const std::vector<Rgb> plain = graded_rgb(gpu, sky(0.4), player_params(1000.0));
  const std::size_t x = kSide / 2;
  INFO("B dedans " << inside[x][2] << ", dehors " << outside[x][2] << ", sans expansion " << plain[x][2]);
  for (std::size_t c = 0; c < 3; ++c) CHECK(outside[x][c] == Approx(inside[x][c]).epsilon(0.03).margin(0.5));
  CHECK(std::abs(inside[x][2] - plain[x][2]) > 1.0);  // l'expansion agit bien
}

TEST_CASE("chaîne HDR : sans pile, la dernière passe ne compresse plus l'image (A41-04)",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  REQUIRE(gpu.grade->set_looks(std::array<const CubeLut*, kLookSlots>{}));
  gpu.grade->set_kwin_match(Grade::KwinMatch{.reference = 203.0, .peak = 1000.0});
  GradeParams params = player_params(1000.0);
  params.look_mixes.fill(0.0);
  // Le blanc sortait à 119 nits : il reste au relèvement des surfaces (233 nits).
  CHECK(chain_level(gpu, 203.0, params) == Approx(203.0 * kAnimeLift).epsilon(0.03));
  CHECK(chain_level(gpu, 40.0, params) == Approx(40.0 * kAnimeLift).epsilon(0.03));
  // La passe coupée : un aplat clair isolé reste une surface, au relèvement fixe (aucun émetteur).
  gpu.grade->set_kwin_match(std::nullopt);
  CHECK_FALSE(gpu.grade->output());
  CHECK(graded(gpu, halo(), params)[128] == Approx(195.0 * kAnimeLift).epsilon(0.03));
}

TEST_CASE("chaîne HDR : un écran hors bornes est borné une fois, shader et dernière passe ensemble",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  gpu.grade->set_kwin_match(Grade::KwinMatch{.reference = 1000.0, .peak = 10000.0});
  const auto bounded = gpu.grade->output();
  // Une luminosité SDR de 1 200 nits et un pic de 12 000 : la même courbe qu'aux bornes.
  gpu.grade->set_kwin_match(Grade::KwinMatch{.reference = 1200.0, .peak = 12000.0});
  REQUIRE(bounded);
  CHECK(gpu.grade->output() == bounded);
  CHECK(gpu.grade->param("kwin_ref") == 1000.0F);
  gpu.grade->set_kwin_match(std::nullopt);
}

TEST_CASE("sortie SDR de l'anime : le vrai noir OLED s'applique (A41-07)", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  REQUIRE(gpu.grade->set_looks(std::array<const CubeLut*, kLookSlots>{}));
  GradeParams params = player_params(1000.0);
  sdr_tonemap(params);
  params.sdr_gamma = 2.2;
  const std::vector<std::uint16_t> source = sdr_ramp(0.25, 1.0, 1.0);  // codes de 0 à 0,25
  const std::vector<Rgb> plain = graded_codes(gpu, source, params);
  // Les seuils, en nits de l'image PQ que la dernière passe ramène au SDR : codes 0,02 et 0,06.
  params.black_lo = params.tm_white * std::pow(0.02, 2.2);
  params.black_hi = params.tm_white * std::pow(0.06, 2.2);
  const std::vector<Rgb> black = graded_codes(gpu, source, params);
  const auto code = [](std::size_t x) { return 0.25 * static_cast<double>(x + 1) / kSide; };
  for (std::size_t x = 0; x < black.size(); ++x) {
    if (code(x) < 0.015) CHECK(black[x][0] < 1e-3);
    if (code(x) > 0.09) CHECK(std::abs(black[x][0] - plain[x][0]) < 4e-3);
  }
}

// A41-01 : la pile réduite à une table s'écartait de la pile parcourue LUT par LUT. La mesure donne l'écart
// de l'ancienne table en codes PQ 10 bits, sur les couleurs que le lecteur lui présente : une image SDR
// BT.709 (grille de 48³ codes, gamma 2,4) relevée à 233 nits de blanc et mise en PQ BT.2020.
TEST_CASE("mesure : écart de la table composée à la pile exacte", "[.mesure]") {
  const Pile pile;
  constexpr std::array<std::array<double, 3>, 3> kTo2020{{{0.6274040, 0.3292820, 0.0433136},
                                                          {0.0690970, 0.9195400, 0.0113612},
                                                          {0.0163916, 0.0880132, 0.8955950}}};
  for (const int size : {65, 129}) {
    const CubeLut table = compose_luts(pile.luts, pile.mixes, size);
    std::vector<double> gaps;
    constexpr int kSteps = 48;
    for (int b = 0; b < kSteps; ++b)
      for (int g = 0; g < kSteps; ++g)
        for (int r = 0; r < kSteps; ++r) {
          std::array<double, 3> lin{};
          const std::array<int, 3> rgb{r, g, b};
          for (std::size_t ch = 0; ch < 3; ++ch)
            lin[ch] = std::pow((rgb[ch] + 0.5) / kSteps, 2.4) * 203.0 * kAnimeLift;
          std::array<float, 3> c{};
          for (std::size_t ch = 0; ch < 3; ++ch)
            c[ch] = static_cast<float>(
                pq::from_nits(kTo2020[ch][0] * lin[0] + kTo2020[ch][1] * lin[1] + kTo2020[ch][2] * lin[2]));
          const std::array<float, 3> exact = sample_chain(pile.chain(), c);
          const std::array<float, 3> approx = sample_lut(table, c);
          for (std::size_t ch = 0; ch < 3; ++ch)
            gaps.push_back(1023.0 * std::abs(static_cast<double>(exact[ch]) - approx[ch]));
        }
    std::ranges::sort(gaps);
    double sum = 0.0;
    for (const double gap : gaps) sum += gap;
    std::printf("table de %3d points : écart maximal %5.1f codes PQ 10 bits, 99,9 %% sous %.1f, moyen %.2f\n",
                size, gaps.back(), gaps[gaps.size() * 999 / 1000], sum / static_cast<double>(gaps.size()));
  }
}

TEST_CASE("look : le shader parcourt la pile LUT par LUT, sans table composée (A41-01)",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile pile;
  REQUIRE(gpu.grade->set_looks(pile.luts));
  const CubeLut table = compose_luts(pile.luts, pile.mixes);  // ce que le hook lisait avant
  // Le look seul sur une image PQ de couleurs SDR, pile lue comme une LUT SDR (look_pq à 0) : toutes les
  // couleurs y passent.
  GradeParams params = look_neutral();
  params.look_mixes = pile.mixes;
  for (const auto& [green, blue] : {std::pair{0.8, 0.6}, std::pair{0.35, 0.9}, std::pair{1.0, 1.0}}) {
    const std::vector<std::uint16_t> source = pq_of_sdr_ramp(1.0, green, blue);
    const std::vector<Rgb> out = graded_codes(gpu, source, params, true);
    const std::size_t row = static_cast<std::size_t>(kSide / 2) * kSide;
    double from_chain = 0.0;  // écart moyen du rendu à la pile parcourue, puis à l'ancienne table
    double from_table = 0.0;
    for (std::size_t x = 8; x < out.size(); ++x) {
      // Le chemin d'une LUT SDR dans le hook : l'image en nits BT.709 linéaire (blanc de la LUT à 1, ce qui
      // dépasse mis de côté), encodée au gamma 2,4, passée par la pile, puis ramenée en PQ BT.2020.
      std::array<double, 3> n2020{};
      for (std::size_t c = 0; c < 3; ++c) n2020[c] = pq_to_nits(source[(row + x) * 4 + c] / 65535.0);
      const std::array<double, 3> lin{
          ((1.6604910 * n2020[0]) - (0.5876411 * n2020[1]) - (0.0728499 * n2020[2])) / params.look_white,
          ((-0.1245505 * n2020[0]) + (1.1328999 * n2020[1]) - (0.0083494 * n2020[2])) / params.look_white,
          ((-0.0181508 * n2020[0]) - (0.1005789 * n2020[1]) + (1.1187297 * n2020[2])) / params.look_white};
      const double over = std::max({lin[0], lin[1], lin[2], 1.0});
      std::array<float, 3> in{};
      for (std::size_t c = 0; c < 3; ++c)
        in[c] = static_cast<float>(std::pow(std::max(lin[c], 0.0) / over, 1.0 / 2.4));
      const auto codes = [&](const std::array<float, 3>& looked) {
        std::array<double, 3> n709{};
        for (std::size_t c = 0; c < 3; ++c)
          n709[c] = std::pow(std::max(static_cast<double>(looked[c]), 0.0), 2.4) * over * params.look_white;
        return std::array<double, 3>{
            nits_to_pq((0.6274040 * n709[0]) + (0.3292820 * n709[1]) + (0.0433136 * n709[2])),
            nits_to_pq((0.0690970 * n709[0]) + (0.9195400 * n709[1]) + (0.0113612 * n709[2])),
            nits_to_pq((0.0163916 * n709[0]) + (0.0880132 * n709[1]) + (0.8955950 * n709[2]))};
      };
      const std::array<double, 3> exact = codes(sample_chain(pile.chain(), in));
      const std::array<double, 3> approx = codes(sample_lut(table, in));
      for (std::size_t c = 0; c < 3; ++c) {
        from_chain += std::abs(out[x][c] - exact[c]);
        from_table += std::abs(out[x][c] - approx[c]);
      }
    }
    const double count = 3.0 * static_cast<double>(out.size() - 8);
    INFO("vert " << green << ", bleu " << blue << " : écart moyen à la pile " << from_chain / count
                 << ", à la table de 65 points " << from_table / count);
    // Quatre codes sur 1 023 en moyenne : onze lectures trilinéaires du GPU, aux poids de 8 bits, sur une
    // pile d'essai qui replie les clairs vers le noir (pente jusqu'à 10 en codes PQ, là où l'écart se fait).
    CHECK(from_chain / count < 4e-3);
    CHECK(from_chain < from_table);
  }
  // Une intensité change sans relire le hook : le //!PARAM suit, l'image aussi.
  const pl_hook* before = gpu.grade->hooks()[1];
  params.look_mixes[1] = 0.25;
  gpu.grade->set_params(params);
  CHECK(gpu.grade->hooks()[1] == before);
}

}  // namespace kirari::render
