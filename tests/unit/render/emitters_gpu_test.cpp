// Anime HDR highlight and light detector (emitters.hook, kg_rise in grade-pass.glsl): checks on the GPU the
// absence of false positives (white flat areas, pale skin, blue sky, red jacket at night, sunset), the rise
// of real emitters (green magic, orange fire, cyan-white Zoltraak beam) in the margin above surfaces (400 ->
// 1000 nits), translation invariance and identity at 0.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "grade_chain_support.h"

namespace kirari::render {
namespace {

using namespace gpu_test;
using Catch::Approx;

// Converts an SDR BT.709 triplet (0..1, gamma 2.4) to a 16-bit PQ BT.2020 code (white at 203 nits).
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

// A real synthetic emitter: incandescent white core + smooth green/cyan radial halo on a dark background,
// centered at (cx, cy).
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

TEST_CASE("HDR emitters: no false positive on white flats, pale skin, blue sky or dark gray",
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
       {Trap{"uniform white", 1.0, 1.0, 1.0}, Trap{"pale peach skin", 0.96, 0.85, 0.77},
        Trap{"face at sunset", 0.98, 0.77, 0.38}, Trap{"sunset sky", 0.99, 0.43, 0.20},
        Trap{"daytime blue sky", 0.43, 0.73, 0.96}, Trap{"pale gray in a dark room", 0.45, 0.48, 0.50}}) {
    const auto src = flat_sdr(trap.r, trap.g, trap.b);
    const double y_off = luma_nits(graded_rgb(gpu, src, off)[kSide / 2]);
    const double y_on = luma_nits(graded_rgb(gpu, src, on)[kSide / 2]);
    INFO(trap.name << ": without " << y_off << " nits, with " << y_on << " nits");
    CHECK(y_on == Approx(y_off).epsilon(0.01).margin(0.5));
  }

  // A slit of cloudy sky (pale blue-white) squeezed between two dark masses (OPM 0:53 trap): must stay at
  // surface level, without a false positive.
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
  INFO("slit of cloudy sky: without " << slit_off << " nits, with " << slit_on << " nits");
  CHECK(slit_on == Approx(slit_off).epsilon(0.01).margin(1.0));

  // Diffuse red jacket in a night street (Akira trap: hi=0.89, sat=0.82, but lum=0.46).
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
  INFO("red jacket at night: without " << jkt_off << " nits, with " << jkt_on << " nits");
  CHECK(jkt_on == Approx(jkt_off).epsilon(0.01).margin(1.0));

  gpu.grade->set_kwin_match(std::nullopt);
}

TEST_CASE("HDR emitters: a real glow rises toward the peak and stays invariant under translation",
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
  INFO("core: without " << core_off << " nits, with " << core_on << " nits; background: " << bg_off << " -> "
                        << bg_on << " nits");
  CHECK(core_off < 430.0);
  CHECK(core_on > 700.0);
  CHECK(core_on <= 1005.0);
  CHECK(bg_on == Approx(bg_off).epsilon(0.02).margin(0.2));

  // Translation invariance (no 8x8 grid and no flicker during a pan).
  for (const int shift : {1, 2, 3, 5, 7}) {
    const auto shifted = glowing_orb(128.0 + shift, 128.0);
    const double peak_shifted =
        luma_nits(graded_rgb(gpu, shifted, on)[static_cast<std::size_t>(128 + shift)]);
    INFO("shift " << shift << " px: " << peak_shifted << " nits against " << core_on);
    CHECK(peak_shifted == Approx(core_on).epsilon(0.03));
  }

  // Intense orange-yellow flame and cyan-white beam (Zoltraak) in a night scene: must rise.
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
  INFO("orange fire beam: without " << fire_off << " nits, with " << fire_on << " nits");
  CHECK(fire_on > fire_off * 1.45);

  const auto zoltraak = synth_beam(0.86, 0.92, 0.90, 0.16, 0.22, 0.58);
  const double zol_off = luma_nits(graded_rgb(gpu, zoltraak, off)[128]);
  const double zol_on = luma_nits(graded_rgb(gpu, zoltraak, on)[128]);
  INFO("cyan-white beam (Zoltraak): without " << zol_off << " nits, with " << zol_on << " nits");
  CHECK(zol_on > zol_off * 1.45);

  gpu.grade->set_kwin_match(std::nullopt);
}

// Renders a W x H image (bright orb of radius `scale` times the 1080p one) and returns the luminance nits at
// the center.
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

TEST_CASE("HDR emitters: the same scene rises alike in 1080p, 1440p and 4K",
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

TEST_CASE("measure: 4K GPU cost of the emitter detector", "[.measure][gpu][emitters]") {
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
  tp.blit_dst = true;  // to clear it
  pl_tex in = pl_tex_create(g, &tp);
  tp.blit_dst = false;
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
      "4K HDR grade (3840x2160, 3D table): without detector %.3f ms, with detector %.3f ms (difference %+.3f "
      "ms)\n",
      ms_off, ms_on, ms_on - ms_off);
  pl_tex_destroy(g, &in);
  pl_tex_destroy(g, &out);
  gpu.grade->set_kwin_match(std::nullopt);
}

// The detector halves its image down to 1/64: the textures of a tiny video keep at least one pixel, without
// which libplacebo stops the process.
TEST_CASE("HDR emitters: an image smaller than the detector's reduction is graded",
          "[render][gpu][emitters]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  GradeParams params = player_params(1000.0);
  params.emit_strength = 1.0;
  for (const auto& [width, height] :
       {std::pair{40, 20}, std::pair{20, 40}, std::pair{16, 16}, std::pair{4, 2}, std::pair{1, 1}}) {
    INFO(width << "x" << height);
    std::vector<std::uint16_t> source(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4);
    const auto grey = sdr709_to_pq16(0.5, 0.5, 0.5);
    for (std::size_t i = 0; i < source.size(); i += 4)
      std::ranges::copy(grey, source.begin() + static_cast<long>(i));
    const std::vector<std::uint16_t> out = graded_image(gpu, source, params, width, height);
    CHECK(out.front() > 0);
  }
}

}  // namespace kirari::render
