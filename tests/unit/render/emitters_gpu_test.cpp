// Détecteur d'éclats et lumières HDR anime (anime-hdr-anime.hook, anime-hdr-black.hook) :
// vérifie sur le GPU l'absence de faux positifs (aplats blancs, peau pâle, ciel bleu, blouson rouge de nuit,
// coucher de soleil), la montée des vrais émetteurs (magie verte, feu orange, faisceau cyan-blanc Zoltraak)
// dans la marge au-dessus des surfaces (400 -> 1000 nits), l'invariance par translation et l'identité à 0.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "grade_chain_support.h"

namespace kirari::render {
namespace {

using namespace gpu_test;
using Catch::Approx;

// Convertit un triplet SDR BT.709 (0..1, gamma 2,4) en code PQ BT.2020 16 bits (blanc à 203 nits).
std::array<std::uint16_t, 4> sdr709_to_pq16(double r, double g, double b) {
  const double rl = std::pow(std::clamp(r, 0.0, 1.0), 2.4) * 203.0;
  const double gl = std::pow(std::clamp(g, 0.0, 1.0), 2.4) * 203.0;
  const double bl = std::pow(std::clamp(b, 0.0, 1.0), 2.4) * 203.0;
  const double r2020 = (0.6274040 * rl) + (0.3292820 * gl) + (0.0433136 * bl);
  const double g2020 = (0.0690970 * rl) + (0.9195400 * gl) + (0.0113612 * bl);
  const double b2020 = (0.0163916 * rl) + (0.0880132 * gl) + (0.8955950 * bl);
  const auto enc = [](double n) { return static_cast<std::uint16_t>(std::lround(nits_to_pq(n) * 65535.0)); };
  return {enc(r2020), enc(g2020), enc(b2020), 65535};
}

std::vector<std::uint16_t> flat_sdr(double r, double g, double b) {
  const auto px = sdr709_to_pq16(r, g, b);
  std::vector<std::uint16_t> out(static_cast<std::size_t>(kSide) * kSide * 4);
  for (std::size_t i = 0; i < out.size(); i += 4) std::ranges::copy(px, out.begin() + static_cast<long>(i));
  return out;
}

// Un vrai émetteur synthétique : cœur blanc incandescent + halo radial vert/cyan lisse sur fond sombre,
// centré à (cx, cy).
std::vector<std::uint16_t> glowing_orb(double cx, double cy) {
  std::vector<std::uint16_t> out(static_cast<std::size_t>(kSide) * kSide * 4);
  for (int y = 0; y < kSide; ++y) {
    for (int x = 0; x < kSide; ++x) {
      const double dx = x - cx;
      const double dy = y - cy;
      const double r2 = (dx * dx) + (dy * dy);
      const double core = std::exp(-r2 / (2.0 * 7.0 * 7.0));
      const double halo = std::exp(-r2 / (2.0 * 18.0 * 18.0));
      const double r = std::clamp(0.08 + (0.92 * core) + (0.10 * halo), 0.0, 1.0);
      const double g = std::clamp(0.10 + (0.90 * core) + (0.82 * halo), 0.0, 1.0);
      const double b = std::clamp(0.12 + (0.88 * core) + (0.70 * halo), 0.0, 1.0);
      const auto px = sdr709_to_pq16(r, g, b);
      const std::size_t idx = (static_cast<std::size_t>(y) * kSide + static_cast<std::size_t>(x)) * 4;
      std::ranges::copy(px, out.begin() + static_cast<long>(idx));
    }
  }
  return out;
}

double luma_nits(const Rgb& px) {
  return (0.2627 * px[0]) + (0.6780 * px[1]) + (0.0593 * px[2]);
}

}  // namespace

TEST_CASE("émetteurs HDR : aucun faux positif sur aplats blancs, peau pâle, ciel bleu ni gris sombre",
          "[render][gpu][chain][emitters]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  set_player_output(gpu, stack, 1000.0);
  GradeParams off = player_params(1000.0);
  off.white_level = 0.40;
  off.an_gamut = 1.0;
  off.emit_strength = 0.0;
  GradeParams on = off;
  on.emit_strength = 1.0;

  struct Trap {
    const char* name;
    double r, g, b;
  };
  for (const Trap& trap :
       {Trap{"blanc uniforme", 1.0, 1.0, 1.0}, Trap{"peau pêche pâle", 0.96, 0.85, 0.77},
        Trap{"visage au coucher du soleil", 0.98, 0.77, 0.38},
        Trap{"ciel coucher de soleil", 0.99, 0.43, 0.20}, Trap{"ciel bleu diurne", 0.43, 0.73, 0.96},
        Trap{"gris pâle en salle sombre", 0.45, 0.48, 0.50}}) {
    const auto src = flat_sdr(trap.r, trap.g, trap.b);
    const double y_off = luma_nits(graded_rgb(gpu, src, off)[kSide / 2]);
    const double y_on = luma_nits(graded_rgb(gpu, src, on)[kSide / 2]);
    INFO(trap.name << " : sans " << y_off << " nits, avec " << y_on << " nits");
    CHECK(y_on == Approx(y_off).epsilon(0.01).margin(0.5));
  }

  // Fente de ciel nuageux (bleu-blanc pâle) coincée entre deux masses sombres (piège OPM 0:53) :
  // doit rester au niveau des surfaces, sans faux positif.
  std::vector<std::uint16_t> sky_slit(static_cast<std::size_t>(kSide) * kSide * 4);
  for (int y = 0; y < kSide; ++y) {
    const bool in_slit = y >= (kSide / 2 - 14) && y <= (kSide / 2 + 14);
    const auto px = in_slit ? sdr709_to_pq16(0.91, 0.96, 0.98) : sdr709_to_pq16(0.04, 0.04, 0.08);
    for (int x = 0; x < kSide; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * kSide + static_cast<std::size_t>(x)) * 4;
      std::ranges::copy(px, sky_slit.begin() + static_cast<long>(idx));
    }
  }
  const double slit_off = luma_nits(graded_rgb(gpu, sky_slit, off)[kSide / 2]);
  const double slit_on = luma_nits(graded_rgb(gpu, sky_slit, on)[kSide / 2]);
  INFO("fente de ciel nuageux : sans " << slit_off << " nits, avec " << slit_on << " nits");
  CHECK(slit_on == Approx(slit_off).epsilon(0.01).margin(1.0));

  // Blouson rouge diffus dans une rue nocturne (piège Akira : hi=0,89, sat=0,82, mais lum=0,46).
  std::vector<std::uint16_t> red_jacket(static_cast<std::size_t>(kSide) * kSide * 4);
  for (int y = 0; y < kSide; ++y) {
    for (int x = 0; x < kSide; ++x) {
      const bool in_box = std::abs(x - kSide / 2) <= 24 && std::abs(y - kSide / 2) <= 28;
      const auto px = in_box ? sdr709_to_pq16(0.89, 0.16, 0.18) : sdr709_to_pq16(0.05, 0.05, 0.06);
      const std::size_t idx = (static_cast<std::size_t>(y) * kSide + static_cast<std::size_t>(x)) * 4;
      std::ranges::copy(px, red_jacket.begin() + static_cast<long>(idx));
    }
  }
  const double jkt_off = luma_nits(graded_rgb(gpu, red_jacket, off)[kSide / 2]);
  const double jkt_on = luma_nits(graded_rgb(gpu, red_jacket, on)[kSide / 2]);
  INFO("blouson rouge de nuit : sans " << jkt_off << " nits, avec " << jkt_on << " nits");
  CHECK(jkt_on == Approx(jkt_off).epsilon(0.01).margin(1.0));

  gpu.grade->set_kwin_match(std::nullopt);
}

TEST_CASE("émetteurs HDR : une vraie lueur monte vers le pic et reste invariante par translation",
          "[render][gpu][chain][emitters]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  set_player_output(gpu, stack, 1000.0);
  GradeParams off = player_params(1000.0);
  off.white_level = 0.40;
  off.an_gamut = 1.0;
  off.emit_strength = 0.0;
  GradeParams on = off;
  on.emit_strength = 1.0;

  const auto orb0 = glowing_orb(128.0, 128.0);
  const auto line_off = graded_rgb(gpu, orb0, off);
  const auto line_on = graded_rgb(gpu, orb0, on);
  const double core_off = luma_nits(line_off[128]);
  const double core_on = luma_nits(line_on[128]);
  const double bg_off = luma_nits(line_off[16]);
  const double bg_on = luma_nits(line_on[16]);
  INFO("cœur : sans " << core_off << " nits, avec " << core_on << " nits ; fond : " << bg_off << " -> "
                      << bg_on << " nits");
  CHECK(core_off < 430.0);
  CHECK(core_on > 700.0);
  CHECK(core_on <= 1005.0);
  CHECK(bg_on == Approx(bg_off).epsilon(0.02).margin(0.2));

  // Invariance par translation (pas de grille 8x8 ni de flicker lors d'un panoramique).
  for (const int shift : {1, 2, 3, 5, 7}) {
    const auto shifted = glowing_orb(128.0 + shift, 128.0);
    const double peak_shifted =
        luma_nits(graded_rgb(gpu, shifted, on)[static_cast<std::size_t>(128 + shift)]);
    INFO("décalage " << shift << " px : " << peak_shifted << " nits contre " << core_on);
    CHECK(peak_shifted == Approx(core_on).epsilon(0.03));
  }

  // Flamme orange-jaune intense et faisceau cyan-blanc (Zoltraak) en scène nocturne : doivent monter.
  const auto synth_beam = [&](double r_c, double g_c, double b_c, double r_h, double g_h, double b_h) {
    std::vector<std::uint16_t> buf(static_cast<std::size_t>(kSide) * kSide * 4);
    for (int y = 0; y < kSide; ++y) {
      for (int x = 0; x < kSide; ++x) {
        const double dy = y - 128.0;
        const double core = std::exp(-(dy * dy) / (2.0 * 9.0 * 9.0));
        const double halo = std::exp(-(dy * dy) / (2.0 * 22.0 * 22.0));
        const double r = std::clamp(0.05 + (r_c * core) + (r_h * halo * (1.0 - core)), 0.0, 1.0);
        const double g = std::clamp(0.05 + (g_c * core) + (g_h * halo * (1.0 - core)), 0.0, 1.0);
        const double b = std::clamp(0.07 + (b_c * core) + (b_h * halo * (1.0 - core)), 0.0, 1.0);
        const auto px = sdr709_to_pq16(r, g, b);
        const std::size_t idx = (static_cast<std::size_t>(y) * kSide + static_cast<std::size_t>(x)) * 4;
        std::ranges::copy(px, buf.begin() + static_cast<long>(idx));
      }
    }
    return buf;
  };
  const auto fire = synth_beam(0.94, 0.56, 0.08, 0.90, 0.34, 0.04);
  const double fire_off = luma_nits(graded_rgb(gpu, fire, off)[128]);
  const double fire_on = luma_nits(graded_rgb(gpu, fire, on)[128]);
  INFO("faisceau feu orange : sans " << fire_off << " nits, avec " << fire_on << " nits");
  CHECK(fire_on > fire_off * 1.45);

  const auto zoltraak = synth_beam(0.86, 0.92, 0.90, 0.16, 0.22, 0.58);
  const double zol_off = luma_nits(graded_rgb(gpu, zoltraak, off)[128]);
  const double zol_on = luma_nits(graded_rgb(gpu, zoltraak, on)[128]);
  INFO("faisceau cyan-blanc (Zoltraak) : sans " << zol_off << " nits, avec " << zol_on << " nits");
  CHECK(zol_on > zol_off * 1.45);

  gpu.grade->set_kwin_match(std::nullopt);
}

// Rend une image W x H (orbe lumineux de rayon `scale` fois celui du 1080p) et rend les nits de luminance au
// centre.
static double orb_core_nits(Gpu& gpu, int w, int h, double scale, const GradeParams& params) {
  const auto size_w = static_cast<std::size_t>(w);
  std::vector<std::uint16_t> src(size_w * static_cast<std::size_t>(h) * 4);
  const double cx = w / 2.0;
  const double cy = h / 2.0;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const double r2 = ((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (scale * scale);
      const double core = std::exp(-r2 / (2.0 * 14.0 * 14.0));
      const double halo = std::exp(-r2 / (2.0 * 36.0 * 36.0));
      const auto px = sdr709_to_pq16(std::clamp(0.08 + (0.92 * core) + (0.10 * halo), 0.0, 1.0),
                                     std::clamp(0.10 + (0.90 * core) + (0.82 * halo), 0.0, 1.0),
                                     std::clamp(0.12 + (0.88 * core) + (0.70 * halo), 0.0, 1.0));
      std::ranges::copy(
          px, src.begin() + static_cast<long>(
                                ((static_cast<std::size_t>(y) * size_w) + static_cast<std::size_t>(x)) * 4));
    }
  }
  const pl_gpu g = gpu.vk->gpu;
  pl_tex_params tp{};
  tp.w = w;
  tp.h = h;
  tp.format = pl_find_named_fmt(g, "rgba16");
  tp.sampleable = true;
  tp.host_writable = true;
  tp.initial_data = src.data();
  pl_tex in = pl_tex_create(g, &tp);
  tp.initial_data = nullptr;
  tp.sampleable = false;
  tp.host_writable = false;
  tp.renderable = true;
  tp.host_readable = true;
  pl_tex out = pl_tex_create(g, &tp);
  REQUIRE(in != nullptr);
  REQUIRE(out != nullptr);
  gpu.grade->set_params(params);
  pl_render_params render = pl_render_default_params;
  render.dither_params = nullptr;
  const auto hooks = gpu.grade->hooks();
  render.hooks = hooks.data();
  render.num_hooks = static_cast<int>(hooks.size());
  pl_frame image = frame_of(in, false);
  pl_frame target = frame_of(out, false);
  image.crop = {0, 0, static_cast<float>(w), static_cast<float>(h)};
  target.crop = image.crop;
  REQUIRE(pl_render_image(gpu.renderer, &image, &target, &render));
  CHECK(pl_renderer_get_errors(gpu.renderer).errors == PL_RENDER_ERR_NONE);
  std::vector<std::uint16_t> pixels(src.size());
  pl_tex_transfer_params download{};
  download.tex = out;
  download.ptr = pixels.data();
  REQUIRE(pl_tex_download(g, &download));
  pl_tex_destroy(g, &in);
  pl_tex_destroy(g, &out);
  const std::size_t at = ((static_cast<std::size_t>(h / 2) * size_w) + static_cast<std::size_t>(w / 2)) * 4;
  return luma_nits({pq_to_nits(pixels[at] / 65535.0), pq_to_nits(pixels[at + 1] / 65535.0),
                    pq_to_nits(pixels[at + 2] / 65535.0)});
}

TEST_CASE("émetteurs HDR : la même scène monte pareil en 1080p, 1440p et 4K",
          "[render][gpu][chain][emitters]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  set_player_output(gpu, stack, 1000.0);
  GradeParams on = player_params(1000.0);
  on.white_level = 0.40;
  on.an_gamut = 1.0;
  on.emit_strength = 1.0;
  const double hd = orb_core_nits(gpu, 1920, 1080, 1.0, on);
  const double qhd = orb_core_nits(gpu, 2560, 1440, 4.0 / 3.0, on);
  const double uhd = orb_core_nits(gpu, 3840, 2160, 2.0, on);
  INFO("1080p " << hd << " nits, 1440p " << qhd << " nits, 4K " << uhd << " nits");
  CHECK(hd > 700.0);
  CHECK(qhd == Approx(hd).epsilon(0.04));
  CHECK(uhd == Approx(hd).epsilon(0.04));
  gpu.grade->set_kwin_match(std::nullopt);
}

TEST_CASE("mesure : coût GPU 4K du détecteur d'émetteurs", "[.mesure][gpu][emitters]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  set_player_output(gpu, stack, 1000.0);
  const pl_gpu g = gpu.vk->gpu;
  constexpr int kW = 3840;
  constexpr int kH = 2160;
  pl_tex_params tp{};
  tp.w = kW;
  tp.h = kH;
  tp.format = pl_find_named_fmt(g, "rgba16");
  tp.sampleable = true;
  tp.renderable = true;
  pl_tex in = pl_tex_create(g, &tp);
  pl_tex out = pl_tex_create(g, &tp);
  REQUIRE(in != nullptr);
  REQUIRE(out != nullptr);
  pl_tex_clear(g, in, std::array<float, 4>{0.5F, 0.5F, 0.5F, 1.0F}.data());
  const pl_frame image = frame_of(in, false);
  const pl_frame target = frame_of(out, false);

  const auto bench = [&](double emit_strength) {
    GradeParams p = player_params(1000.0);
    p.white_level = 0.40;
    p.an_gamut = 1.0;
    p.look_table = 1.0;
    p.emit_strength = emit_strength;
    gpu.grade->set_params(p);
    pl_render_params render = pl_render_default_params;
    render.dither_params = nullptr;
    const auto hooks = gpu.grade->hooks();
    render.hooks = hooks.data();
    render.num_hooks = static_cast<int>(hooks.size());
    for (int i = 0; i < 5; ++i) REQUIRE(pl_render_image(gpu.renderer, &image, &target, &render));
    pl_gpu_finish(g);
    constexpr int kIters = 40;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) REQUIRE(pl_render_image(gpu.renderer, &image, &target, &render));
    pl_gpu_finish(g);
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
  };

  const double ms_off = bench(0.0);
  const double ms_on = bench(1.0);
  std::printf(
      "grade HDR 4K (3840x2160, table 3D) : sans detecteur %.3f ms, avec detecteur %.3f ms (ecart %+.3f "
      "ms)\n",
      ms_off, ms_on, ms_on - ms_off);
  pl_tex_destroy(g, &in);
  pl_tex_destroy(g, &out);
  gpu.grade->set_kwin_match(std::nullopt);
}

}  // namespace kirari::render
