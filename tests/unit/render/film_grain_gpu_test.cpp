// AV1 grain resynthesis at display time (render/film_grain.h), judged against libplacebo itself: the grain it
// applies to a YCbCr image at render time (pl_frame::film_grain), and our hook applied to the same image
// rendered first without grain. Lavapipe is enough; without a Vulkan device, the test is skipped.
#include <cmath>
#include <cstdint>
#include <set>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <libplacebo/renderer.h>

#include "core/frame.h"
#include "grade_gpu_support.h"
#include "render/film_grain.h"

namespace kirari::render {
namespace {

using namespace gpu_test;

// A medium AV1 grain: luma and chroma derived from luma, order-2 template, overlap.
Av1Grain test_grain() {
  Av1Grain g;
  g.width = kSide;
  g.height = kSide;
  g.bit_depth = 8;
  g.matrix = ColorMatrix::Bt709;
  g.range = ColorRange::Limited;
  g.seed = 4321;
  g.num_y_points = 2;
  g.y_points[0] = {0, 60};
  g.y_points[1] = {255, 60};
  g.chroma_scaling_from_luma = true;
  g.scaling_shift = 10;
  g.ar_coeff_lag = 2;
  for (std::size_t i = 0; i < 12; ++i) g.ar_coeffs_y[i] = static_cast<std::int8_t>((i % 3) * 6 - 4);
  g.ar_coeff_shift = 7;
  g.overlap = true;
  return g;
}

// An 8-bit YCbCr image stored in 16 bits (aligned high), smooth: no RGB outside [0, 1].
std::vector<std::uint16_t> ycc_pixels() {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
  for (int y = 0; y < kSide; ++y) {
    for (int x = 0; x < kSide; ++x) {
      const std::size_t at = (static_cast<std::size_t>(y) * kSide + static_cast<std::size_t>(x)) * 4;
      pixels[at] = static_cast<std::uint16_t>((60 + (x + 2 * y) % 140) << 8);
      pixels[at + 1] = static_cast<std::uint16_t>((122 + x % 12) << 8);
      pixels[at + 2] = static_cast<std::uint16_t>((126 + y % 8) << 8);
      pixels[at + 3] = 0xFFFF;
    }
  }
  return pixels;
}

struct Textures {
  pl_gpu gpu;
  pl_tex source = nullptr;
  pl_tex target = nullptr;
  explicit Textures(pl_gpu g, const std::vector<std::uint16_t>& pixels, int side = kSide) : gpu(g) {
    pl_tex_params p{};
    p.w = side;
    p.h = side;
    p.format = pl_find_named_fmt(g, "rgba16");
    p.sampleable = true;
    p.host_writable = true;
    p.initial_data = pixels.data();
    source = pl_tex_create(g, &p);
    p.initial_data = nullptr;
    p.renderable = true;
    p.host_readable = true;
    target = pl_tex_create(g, &p);
  }
  ~Textures() {
    pl_tex_destroy(gpu, &source);
    pl_tex_destroy(gpu, &target);
  }
  Textures(const Textures&) = delete;
  Textures& operator=(const Textures&) = delete;
};

std::vector<std::uint16_t> download(pl_gpu gpu, pl_tex tex) {
  const auto side = static_cast<std::size_t>(tex->params.w);
  std::vector<std::uint16_t> pixels(side * side * 4);
  pl_tex_transfer_params d{};
  d.tex = tex;
  d.ptr = pixels.data();
  REQUIRE(pl_tex_download(gpu, &d));
  return pixels;
}

// The YCbCr image rendered in RGB, with or without libplacebo's grain.
std::vector<std::uint16_t> render_ycc(Gpu& gpu, const std::vector<std::uint16_t>& ycc,
                                      const Av1Grain* grain) {
  Textures t(gpu.vk->gpu, ycc);
  pl_frame image{};
  image.num_planes = 1;
  image.planes[0].texture = t.source;
  image.planes[0].components = 3;
  image.planes[0].component_mapping[0] = PL_CHANNEL_Y;
  image.planes[0].component_mapping[1] = PL_CHANNEL_CB;
  image.planes[0].component_mapping[2] = PL_CHANNEL_CR;
  image.repr.sys = PL_COLOR_SYSTEM_BT_709;
  image.repr.levels = PL_COLOR_LEVELS_LIMITED;
  image.repr.bits = {.sample_depth = 16, .color_depth = 8, .bit_shift = 8};
  image.color = sdr_space();
  image.crop = {0, 0, kSide, kSide};
  if (grain != nullptr) image.film_grain = film_grain_data(*grain, 0);
  pl_frame target = frame_of(t.target, true);
  pl_render_params params = pl_render_default_params;
  params.dither_params = nullptr;
  REQUIRE(pl_render_image(gpu.renderer, &image, &target, &params));
  return download(gpu.vk->gpu, t.target);
}

// An RGB image of side pixels per side rendered as is, with or without our hook.
std::vector<std::uint16_t> render_rgb(Gpu& gpu, const std::vector<std::uint16_t>& rgb, const pl_hook* hook,
                                      int side = kSide) {
  Textures t(gpu.vk->gpu, rgb, side);
  pl_frame image = frame_of(t.source, true);
  pl_frame target = frame_of(t.target, true);
  image.crop = target.crop = {0, 0, static_cast<float>(side), static_cast<float>(side)};
  pl_render_params params = pl_render_default_params;
  params.dither_params = nullptr;
  if (hook != nullptr) {
    params.hooks = &hook;
    params.num_hooks = 1;
  }
  REQUIRE(pl_render_image(gpu.renderer, &image, &target, &params));
  return download(gpu.vk->gpu, t.target);
}

// The mean absolute difference over R, G and B, in 8-bit codes.
double mean_gap(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
  double sum = 0.0;
  std::size_t n = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (i % 4 == 3) continue;
    sum += std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])) / 257.0;
    ++n;
  }
  return sum / static_cast<double>(n);
}

}  // namespace

TEST_CASE("AV1 grain: the hook renders the grain libplacebo applies at decoding", "[render][gpu][grain]") {
  Gpu gpu;
  require_device(gpu);
  const Av1Grain grain = test_grain();
  const std::vector<std::uint16_t> ycc = ycc_pixels();
  const std::vector<std::uint16_t> reference = render_ycc(gpu, ycc, &grain);
  const std::vector<std::uint16_t> clean = render_ycc(gpu, ycc, nullptr);
  FilmGrain hook;
  const pl_hook* h = hook.hook_for(&grain, 0);
  REQUIRE(h != nullptr);
  const std::vector<std::uint16_t> ours = render_rgb(gpu, clean, h);
  CHECK(hook.applied() == 1);
  CHECK(hook.failed() == 0);
  const double grain_size = mean_gap(reference, clean);
  const double error = mean_gap(reference, ours);
  INFO("grain " << grain_size << " codes, deviation from libplacebo's grain " << error << " codes");
  CHECK(grain_size > 1.0);
  CHECK(error < 0.1 * grain_size);
}

// The clean image upscaled ×2 by nearest neighbor: each pixel in 2 × 2.
std::vector<std::uint16_t> doubled(const std::vector<std::uint16_t>& pixels) {
  const auto side = static_cast<std::size_t>(kSide);
  std::vector<std::uint16_t> out(side * side * 16);
  for (std::size_t y = 0; y < 2 * side; ++y) {
    for (std::size_t x = 0; x < 2 * side; ++x) {
      for (std::size_t c = 0; c < 4; ++c)
        out[(y * 2 * side + x) * 4 + c] = pixels[((y / 2) * side + x / 2) * 4 + c];
    }
  }
  return out;
}

TEST_CASE("AV1 grain: on a frame upscaled ×2, the grain keeps its strength and the source's size",
          "[render][gpu][grain]") {
  Gpu gpu;
  require_device(gpu);
  const Av1Grain grain = test_grain();
  const std::vector<std::uint16_t> ycc = ycc_pixels();
  const std::vector<std::uint16_t> reference = render_ycc(gpu, ycc, &grain);
  const std::vector<std::uint16_t> clean = render_ycc(gpu, ycc, nullptr);
  const std::vector<std::uint16_t> big_clean = doubled(clean);
  FilmGrain hook;
  const std::vector<std::uint16_t> big = render_rgb(gpu, big_clean, hook.hook_for(&grain, 0), 2 * kSide);
  REQUIRE(hook.applied() == 1);
  // The upscaled grain is the source's: the mean of each 2 × 2 block finds libplacebo's grain again.
  const auto side = static_cast<std::size_t>(kSide);
  std::vector<std::uint16_t> reduced(side * side * 4);
  for (std::size_t y = 0; y < side; ++y) {
    for (std::size_t x = 0; x < side; ++x) {
      for (std::size_t c = 0; c < 4; ++c) {
        double sum = 0.0;
        for (std::size_t k = 0; k < 4; ++k) sum += big[((2 * y + k / 2) * 2 * side + 2 * x + k % 2) * 4 + c];
        reduced[(y * side + x) * 4 + c] = static_cast<std::uint16_t>(sum / 4.0 + 0.5);
      }
    }
  }
  const double grain_size = mean_gap(reference, clean);
  const double error = mean_gap(reference, reduced);
  INFO("grain " << grain_size << " codes, deviation from libplacebo's grain after reduction " << error
                << " codes");
  CHECK(error < 0.35 * grain_size);
}

TEST_CASE("AV1 grain: an intermediate frame receives fresh grain", "[render][gpu][grain]") {
  Gpu gpu;
  require_device(gpu);
  const Av1Grain grain = test_grain();
  const std::vector<std::uint16_t> clean = render_ycc(gpu, ycc_pixels(), nullptr);
  FilmGrain hook;
  const std::vector<std::uint16_t> source = render_rgb(gpu, clean, hook.hook_for(&grain, 0));
  const std::vector<std::uint16_t> between = render_rgb(gpu, clean, hook.hook_for(&grain, 3));
  const std::vector<std::uint16_t> again = render_rgb(gpu, clean, hook.hook_for(&grain, 0));
  CHECK(mean_gap(source, again) == 0.0);
  CHECK(mean_gap(source, between) > 1.0);
}

TEST_CASE("AV1 grain: every instant of a pair has its own seed", "[render][grain]") {
  const Av1Grain grain = test_grain();
  // libplacebo reads the low 16 bits only.
  const auto seed = [&grain](std::int64_t num, std::int64_t den) {
    return static_cast<std::uint16_t>(film_grain_data(grain, grain_salt(num, den)).seed);
  };
  for (std::int64_t den = 2; den <= 10; ++den) {
    std::set<std::uint16_t> seeds{static_cast<std::uint16_t>(grain.seed)};  // the source
    for (std::int64_t num = 1; num < den; ++num) seeds.insert(seed(num, den));
    INFO("x" << den);
    CHECK(seeds.size() == static_cast<std::size_t>(den));
  }
  CHECK(seed(0, 5) == grain.seed);
}

TEST_CASE("AV1 grain: two instants of the same pair do not share their grain", "[render][gpu][grain]") {
  Gpu gpu;
  require_device(gpu);
  const Av1Grain grain = test_grain();
  const std::vector<std::uint16_t> clean = render_ycc(gpu, ycc_pixels(), nullptr);
  FilmGrain hook;
  const std::vector<std::uint16_t> first = render_rgb(gpu, clean, hook.hook_for(&grain, grain_salt(1, 5)));
  const std::vector<std::uint16_t> second = render_rgb(gpu, clean, hook.hook_for(&grain, grain_salt(2, 5)));
  CHECK(mean_gap(first, clean) > 1.0);
  CHECK(mean_gap(first, second) > 1.0);
}

TEST_CASE("AV1 grain: the Grain setting doses the added deviation", "[render][gpu][grain]") {
  Gpu gpu;
  require_device(gpu);
  const Av1Grain grain = test_grain();
  const std::vector<std::uint16_t> clean = render_ycc(gpu, ycc_pixels(), nullptr);
  FilmGrain hook;
  const double full = mean_gap(render_rgb(gpu, clean, hook.hook_for(&grain, 0)), clean);
  hook.set_strength(0.5);
  const double half = mean_gap(render_rgb(gpu, clean, hook.hook_for(&grain, 0)), clean);
  INFO("grain at 100%: " << full << " codes, at 50%: " << half);
  CHECK(full > 1.0);
  CHECK(std::abs(half - 0.5 * full) < 0.1 * full);
  hook.set_strength(0.0);
  CHECK(hook.hook_for(&grain, 0) == nullptr);  // 0%: the image is not touched
}

TEST_CASE("AV1 grain: nothing without visible grain or for an RGB source", "[render][gpu][grain]") {
  FilmGrain hook;
  CHECK(hook.hook_for(nullptr, 0) == nullptr);
  Av1Grain flat = test_grain();
  flat.num_y_points = 0;
  flat.chroma_scaling_from_luma = false;
  CHECK(hook.hook_for(&flat, 0) == nullptr);
  Av1Grain rgb = test_grain();
  rgb.matrix = ColorMatrix::Rgb;
  CHECK(hook.hook_for(&rgb, 0) == nullptr);
}

}  // namespace kirari::render
