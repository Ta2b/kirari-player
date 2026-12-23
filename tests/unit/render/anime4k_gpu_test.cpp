// Anime4K (render/anime4k.h): the embedded shaders read by libplacebo and rendered on a synthetic image.
// Lavapipe is enough; without a Vulkan device, the [gpu] tests are skipped.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <libplacebo/renderer.h>

#include "grade_gpu_support.h"
#include "render/anime4k.h"

namespace kirari::render {
namespace {

using namespace gpu_test;

constexpr int kIn = 128;  // the working image; Anime4K doubles it

// A dark disc with a sharp line on a light background, downscaled by a 4 × 4 mean (a downscaled anime line:
// antialiased edge, which the upscale must keep sharp).
std::vector<std::uint16_t> disc() {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kIn) * kIn * 4);
  for (int y = 0; y < kIn; ++y) {
    for (int x = 0; x < kIn; ++x) {
      double sum = 0.0;
      for (int sy = 0; sy < 4; ++sy) {
        for (int sx = 0; sx < 4; ++sx) {
          const double dx = x + (sx + 0.5) / 4.0 - kIn / 2.0;
          const double dy = y + (sy + 0.5) / 4.0 - kIn / 2.0;
          sum += std::hypot(dx, dy) < kIn / 3.0 ? 0.15 : 0.8;
        }
      }
      const auto code = static_cast<std::uint16_t>(sum / 16.0 * 65535.0 + 0.5);
      const std::size_t at = (static_cast<std::size_t>(y) * kIn + static_cast<std::size_t>(x)) * 4;
      pixels[at] = pixels[at + 1] = pixels[at + 2] = code;
      pixels[at + 3] = 65535;
    }
  }
  return pixels;
}

// The image rendered on a side × side target (red channel, from 0 to 1), with these hooks.
std::vector<double> rendered(Gpu& gpu, const std::vector<std::uint16_t>& source,
                             std::span<const pl_hook* const> hooks, int side) {
  const pl_gpu g = gpu.vk->gpu;
  pl_tex_params tex_params{};
  tex_params.w = kIn;
  tex_params.h = kIn;
  tex_params.format = pl_find_named_fmt(g, "rgba16");
  tex_params.sampleable = true;
  tex_params.host_writable = true;
  tex_params.initial_data = source.data();
  pl_tex in = pl_tex_create(g, &tex_params);
  tex_params.initial_data = nullptr;
  tex_params.sampleable = false;
  tex_params.host_writable = false;
  tex_params.renderable = true;
  tex_params.host_readable = true;
  tex_params.w = side;
  tex_params.h = side;
  pl_tex out = pl_tex_create(g, &tex_params);
  REQUIRE(in != nullptr);
  REQUIRE(out != nullptr);
  pl_render_params render = pl_render_default_params;
  render.dither_params = nullptr;
  render.hooks = hooks.data();
  render.num_hooks = static_cast<int>(hooks.size());
  pl_frame image = frame_of(in, true);
  image.crop = {0, 0, static_cast<float>(kIn), static_cast<float>(kIn)};
  pl_frame target = frame_of(out, true);
  target.crop = {0, 0, static_cast<float>(side), static_cast<float>(side)};
  REQUIRE(pl_render_image(gpu.renderer, &image, &target, &render));
  const auto width = static_cast<std::size_t>(side);
  std::vector<std::uint16_t> pixels(width * width * 4);
  pl_tex_transfer_params download{};
  download.tex = out;
  download.ptr = pixels.data();
  REQUIRE(pl_tex_download(g, &download));
  pl_tex_destroy(g, &in);
  pl_tex_destroy(g, &out);
  std::vector<double> red(width * width);
  for (std::size_t i = 0; i < red.size(); ++i) red[i] = pixels[i * 4] / 65535.0;
  return red;
}

// The steepest slope of the middle row: a sharper edge makes it steeper.
double steepest(const std::vector<double>& image, int side) {
  const auto row = static_cast<std::size_t>(side / 2) * static_cast<std::size_t>(side);
  double best = 0.0;
  for (std::size_t x = 1; x < static_cast<std::size_t>(side); ++x)
    best = std::max(best, std::abs(image[row + x] - image[row + x - 1]));
  return best;
}

double mean_gap(const std::vector<double>& a, const std::vector<double>& b) {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) sum += std::abs(a[i] - b[i]);
  return sum / static_cast<double>(a.size());
}

constexpr std::array kChoices{
    Anime4kChoice{.size = Anime4kSize::Fast, .mode = Anime4kMode::A},
    Anime4kChoice{.size = Anime4kSize::Fast, .mode = Anime4kMode::B},
    Anime4kChoice{.size = Anime4kSize::Fast, .mode = Anime4kMode::C},
    Anime4kChoice{.size = Anime4kSize::Quality, .mode = Anime4kMode::A},
    Anime4kChoice{.size = Anime4kSize::Quality, .mode = Anime4kMode::B},
    Anime4kChoice{.size = Anime4kSize::Quality, .mode = Anime4kMode::C},
};

TEST_CASE("Anime4K: each shader set is read and upscales sharply", "[render][gpu][anime4k]") {
  Gpu gpu;
  require_device(gpu);
  const std::vector<std::uint16_t> source = disc();
  const std::vector<double> plain = rendered(gpu, source, {}, kIn * 2);
  for (const Anime4kChoice choice : kChoices) {
    CAPTURE(name(choice.size), name(choice.mode));
    auto shaders = Anime4k::create(gpu.vk->gpu, choice);
    REQUIRE(shaders);
    CHECK(shaders->choice() == choice);
    CHECK(shaders->hook() != nullptr);
    const std::vector<double> sharp = rendered(gpu, source, std::array{shaders->hook()}, kIn * 2);
    // The shaders ran: the image is not the filter's alone, and the line is steeper.
    CHECK(mean_gap(sharp, plain) > 1e-3);
    CHECK(steepest(sharp, kIn * 2) > steepest(plain, kIn * 2));
    // Highlight clamping (Clamp_Highlights): the light side of the line does not overshoot more than the
    // filter alone (its negative lobes). The dark side, however, deepens: Restore and Anime4K's ×2 strengthen
    // dark lines (on this edge, down to black), that is their job.
    const double plain_high = std::ranges::max(plain);
    CHECK(std::ranges::max(sharp) <= plain_high + 0.004);
    // Flat areas, far from the line, keep their value.
    const auto at = [&](int x, int y) { return sharp[static_cast<std::size_t>(y * kIn * 2 + x)]; };
    CHECK(std::abs(at(kIn, kIn) - 0.15) < 0.01);
    CHECK(std::abs(at(4, 4) - 0.8) < 0.01);
  }
}

TEST_CASE("Anime4K: on a window barely larger than the frame, no ×2", "[render][gpu][anime4k]") {
  // The //!WHEN condition of the ×2 shaders: the window must exceed 1.2 times the image. Below that, the ×2
  // would be downscaled right away, so Anime4K only keeps its restoration (A) or nothing (C).
  Gpu gpu;
  require_device(gpu);
  const std::vector<std::uint16_t> source = disc();
  const int side = kIn + kIn / 8;  // 1,125
  const std::vector<double> plain = rendered(gpu, source, {}, side);
  // C without its ×2: only the highlight ceiling remains, which has nothing to take back.
  auto c = Anime4k::create(gpu.vk->gpu, {.size = Anime4kSize::Fast, .mode = Anime4kMode::C});
  REQUIRE(c);
  const std::vector<double> c_only = rendered(gpu, source, std::array{c->hook()}, side);
  CHECK(mean_gap(c_only, plain) < 5e-3);
  CHECK(steepest(c_only, side) <= steepest(plain, side) + 0.01);
  // A keeps its restoration (without //!WHEN): the line steepens even without ×2.
  auto a = Anime4k::create(gpu.vk->gpu, {.size = Anime4kSize::Fast, .mode = Anime4kMode::A});
  REQUIRE(a);
  const std::vector<double> a_only = rendered(gpu, source, std::array{a->hook()}, side);
  CHECK(steepest(a_only, side) > steepest(c_only, side) + 0.02);
  // And on a window twice as large, C does upscale: it is not the ×2 that is missing from C above.
  CHECK(mean_gap(rendered(gpu, source, std::array{c->hook()}, kIn * 2), rendered(gpu, source, {}, kIn * 2)) >
        1e-3);
}

// An image of the working size, gray, from its code (0 to 255).
std::vector<std::uint16_t> gray_image(const std::function<int(int, int)>& code_at) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kIn) * kIn * 4, 65535);
  for (int y = 0; y < kIn; ++y) {
    for (int x = 0; x < kIn; ++x) {
      const std::size_t at = (static_cast<std::size_t>(y) * kIn + static_cast<std::size_t>(x)) * 4;
      pixels[at] = pixels[at + 1] = pixels[at + 2] = static_cast<std::uint16_t>(code_at(x, y) * 257);
    }
  }
  return pixels;
}

// The windows that are not twice the image: libplacebo then enlarges through its filter, in linear light on a
// sigmoid, where a ceiling measured on the encoded image means nothing.
constexpr std::array kSides{kIn + (kIn / 8), kIn + (kIn / 2), kIn * 2, kIn * 3};

TEST_CASE("Anime4K: flat areas keep their code at every window size", "[render][gpu][anime4k]") {
  Gpu gpu;
  require_device(gpu);
  for (const std::array codes : {std::array{26, 51, 76, 102}, std::array{128, 179, 217, 245}}) {
    const std::vector<std::uint16_t> source = gray_image([&](int x, int y) {
      return codes.at(static_cast<std::size_t>(((y / (kIn / 2)) * 2) + (x / (kIn / 2))));
    });
    for (const Anime4kChoice choice : kChoices) {
      auto shaders = Anime4k::create(gpu.vk->gpu, choice);
      REQUIRE(shaders);
      for (const int side : kSides) {
        // The large networks, slow without a card, at one size.
        if (choice.size == Anime4kSize::Quality && side != kIn + (kIn / 2)) continue;
        const std::vector<double> out = rendered(gpu, source, std::array{shaders->hook()}, side);
        for (int quarter = 0; quarter < 4; ++quarter) {
          const int code = codes.at(static_cast<std::size_t>(quarter));
          CAPTURE(name(choice.size), name(choice.mode), side, code);
          const int x = (side / 4) + ((quarter % 2) * side / 2), y = (side / 4) + ((quarter / 2) * side / 2);
          CHECK(std::abs((out[static_cast<std::size_t>((y * side) + x)] * 255.0) - code) <= 1.0);
        }
      }
    }
  }
}

TEST_CASE("Anime4K: no light halo around the lines at any window size", "[render][gpu][anime4k]") {
  // Black lines, straight and slanted, on a flat of each code: the networks overshoot next to them, the
  // ceiling takes it back.
  Gpu gpu;
  require_device(gpu);
  for (const int code : {102, 153}) {
    const std::vector<std::uint16_t> source = gray_image(
        [&](int x, int y) { return (y < kIn / 2 ? x % 16 < 2 : ((2 * x) + y) % 40 < 5) ? 0 : code; });
    for (const Anime4kChoice choice : kChoices) {
      if (choice.size == Anime4kSize::Quality) continue;
      auto shaders = Anime4k::create(gpu.vk->gpu, choice);
      REQUIRE(shaders);
      for (const int side : kSides) {
        CAPTURE(name(choice.mode), side, code);
        const double halo =
            (std::ranges::max(rendered(gpu, source, std::array{shaders->hook()}, side)) * 255.0) - code;
        const double filter = (std::ranges::max(rendered(gpu, source, {}, side)) * 255.0) - code;
        // Between 1.2 and 2 times the image, the ×2 runs and the filter only reduces: nothing but the ceiling
        // keeps the overshoot. Elsewhere the user's filter enlarges, with its own.
        const bool enlarged_after = side < kIn * 5 / 4 || side > kIn * 2;
        CHECK(halo <= (enlarged_after ? filter : 10.0));
        CHECK(halo >= -1.0);
      }
    }
  }
}

TEST_CASE("Anime4K: once moved, the shader set stays valid", "[render][gpu][anime4k]") {
  Gpu gpu;
  require_device(gpu);
  auto made = Anime4k::create(gpu.vk->gpu, {.size = Anime4kSize::Fast, .mode = Anime4kMode::B});
  REQUIRE(made);
  Anime4k moved = std::move(*made);
  CHECK(made->hook() == nullptr);  // NOLINT(bugprone-use-after-move): the state left behind is empty, that is
                                   // the test
  CHECK(moved.hook() != nullptr);
  auto other = Anime4k::create(gpu.vk->gpu, {.size = Anime4kSize::Quality, .mode = Anime4kMode::C});
  REQUIRE(other);
  moved = std::move(*other);
  CHECK(moved.choice().size == Anime4kSize::Quality);
  CHECK(moved.hook() != nullptr);
}

}  // namespace
}  // namespace kirari::render
