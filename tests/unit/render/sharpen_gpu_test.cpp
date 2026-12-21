// Sharpening on the GPU (render/sharpen.h): the embedded hook rendered by libplacebo on a synthetic step,
// target identical to the source. Lavapipe is enough; without a Vulkan device, the test is skipped.
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libplacebo/renderer.h>

#include "grade_gpu_support.h"
#include "render/sharpen.h"

namespace kirari::render {
namespace {

using namespace gpu_test;

// A vertical step: `dark` on the left, `light` on the right (16-bit codes, gray).
std::vector<std::uint16_t> step(double dark, double light) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
  for (int y = 0; y < kSide; ++y) {
    for (int x = 0; x < kSide; ++x) {
      const auto code = static_cast<std::uint16_t>((x < kSide / 2 ? dark : light) * 65535.0 + 0.5);
      const std::size_t at = (static_cast<std::size_t>(y) * kSide + static_cast<std::size_t>(x)) * 4;
      pixels[at] = pixels[at + 1] = pixels[at + 2] = code;
      pixels[at + 3] = 65535;
    }
  }
  return pixels;
}

// The middle row, in values from 0 to 1 (red channel), after the hook (or without a hook), on a target of
// `side` pixels per side (the source's by default); SDR, or PQ source and target.
std::vector<double> rendered(Gpu& gpu, const std::vector<std::uint16_t>& source, const pl_hook* hook,
                             int side = kSide, bool sdr = true) {
  const pl_gpu g = gpu.vk->gpu;
  pl_tex_params tex_params{};
  tex_params.w = kSide;
  tex_params.h = kSide;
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
  if (hook != nullptr) {
    render.hooks = &hook;
    render.num_hooks = 1;
  }
  const pl_frame image = frame_of(in, sdr);
  pl_frame target = frame_of(out, sdr);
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
  std::vector<double> row(width);
  for (std::size_t x = 0; x < width; ++x) row[x] = pixels[((width / 2) * width + x) * 4] / 65535.0;
  return row;
}

TEST_CASE("sharpness: nothing at 0, a crisper edge without halo, flats intact", "[render][gpu][sharpen]") {
  Gpu gpu;
  require_device(gpu);
  auto sharpen = Sharpen::create(gpu.vk->gpu);
  REQUIRE(sharpen);
  CHECK(sharpen->hook() == nullptr);  // strength 0: no hook set
  sharpen->set_strength(2.0);
  CHECK(sharpen->strength() == 1.0);  // clamped
  REQUIRE(sharpen->hook() != nullptr);

  const std::vector<std::uint16_t> source = step(0.3, 0.6);
  const std::vector<double> plain = rendered(gpu, source, nullptr);
  const std::vector<double> sharp = rendered(gpu, source, sharpen->hook());
  const auto edge = static_cast<std::size_t>(kSide / 2);
  // The edge deepens on the dark side and rises on the light side, by at most a quarter of the difference
  // (sharpen.hook: pad).
  CHECK(sharp[edge - 1] < plain[edge - 1] - 0.005);
  CHECK(sharp[edge] > plain[edge] + 0.005);
  CHECK(sharp[edge - 1] >= 0.3 - 0.25 * 0.3 - 0.002);
  CHECK(sharp[edge] <= 0.6 + 0.25 * 0.3 + 0.002);
  // Far from the edge, the flat area does not move, up to the precision of the hook's intermediate texture
  // (half float: a step of 0.0005 around 0.6).
  CHECK(sharp[10] == Catch::Approx(plain[10]).margin(1e-3));
  CHECK(sharp[kSide - 10] == Catch::Approx(plain[kSide - 10]).margin(1e-3));

  // The grain of a dark flat area (±0.3% checkerboard around 4%) is not strengthened.
  std::vector<std::uint16_t> grain(static_cast<std::size_t>(kSide) * kSide * 4);
  for (int y = 0; y < kSide; ++y) {
    for (int x = 0; x < kSide; ++x) {
      const auto code = static_cast<std::uint16_t>(((x + y) % 2 == 0 ? 0.043 : 0.037) * 65535.0 + 0.5);
      const std::size_t at = (static_cast<std::size_t>(y) * kSide + static_cast<std::size_t>(x)) * 4;
      grain[at] = grain[at + 1] = grain[at + 2] = code;
      grain[at + 3] = 65535;
    }
  }
  const std::vector<double> grain_plain = rendered(gpu, grain, nullptr);
  const std::vector<double> grain_sharp = rendered(gpu, grain, sharpen->hook());
  CHECK(grain_sharp[100] == Catch::Approx(grain_plain[100]).margin(2e-4));
  CHECK(grain_sharp[101] == Catch::Approx(grain_plain[101]).margin(2e-4));
}

// The edge is measured in encoded values whatever the window size. Before, a downscaled or upscaled image
// reached the hook in linear light: a quarter of the local difference there was worth much more once encoded,
// and the dark side of an edge plunged.
TEST_CASE("sharpness: the same bounded fringe in a reduced or enlarged window", "[render][gpu][sharpen]") {
  Gpu gpu;
  require_device(gpu);
  auto sharpen = Sharpen::create(gpu.vk->gpu);
  REQUIRE(sharpen);
  sharpen->set_strength(1.0);
  const std::vector<std::uint16_t> source = step(0.3, 0.6);
  for (const int side : {kSide / 2, kSide, kSide * 2}) {
    CAPTURE(side);
    const std::vector<double> plain = rendered(gpu, source, nullptr, side);
    const std::vector<double> sharp = rendered(gpu, source, sharpen->hook(), side);
    const auto [plain_low, plain_high] = std::ranges::minmax(plain);
    const auto [low, high] = std::ranges::minmax(sharp);
    INFO("without sharpness " << plain_low << " to " << plain_high << ", with " << low << " to " << high);
    // The scaling filter has its own lobes: sharpening only adds its quarter of the difference to them.
    CHECK(low >= plain_low - 0.25 * 0.3 - 0.004);
    CHECK(high <= plain_high + 0.25 * 0.3 + 0.004);
    CHECK(high - low > plain_high - plain_low + 0.01);  // and it acts
  }
}

// An HDR source must not be linearized by the hook (E23-03): a LINEAR pass made libplacebo scale it in linear
// light as soon as its FBO is floating point, and the hook read that light (1.0 = 203 nits) as PQ codes.
TEST_CASE("sharpness on an HDR source: scaled as without it, sharpened in PQ codes",
          "[render][gpu][sharpen]") {
  Gpu gpu;
  require_device(gpu);
  auto sharpen = Sharpen::create(gpu.vk->gpu);
  REQUIRE(sharpen);
  // A step from 100 to 1000 nits in PQ codes (0.51 and 0.75): above 203 nits on both sides.
  const std::vector<std::uint16_t> source = step(0.5081, 0.7518);
  for (const int side : {kSide / 2, kSide * 2}) {
    CAPTURE(side);
    const std::vector<double> plain = rendered(gpu, source, nullptr, side, false);
    // A minimal strength: the scaling of the image is the one it has without sharpening, to the precision of
    // the hook's intermediate texture (half float).
    sharpen->set_strength(1e-6);
    const std::vector<double> faint = rendered(gpu, source, sharpen->hook_for(false), side, false);
    for (std::size_t x = 0; x < plain.size(); ++x) {
      CAPTURE(x);
      CHECK(faint[x] == Catch::Approx(plain[x]).margin(1.0 / 1023.0));
    }
    // Full strength: the edge is sharpened, bright as it is, within its bounded fringe.
    sharpen->set_strength(1.0);
    const std::vector<double> sharp = rendered(gpu, source, sharpen->hook_for(false), side, false);
    const auto [plain_low, plain_high] = std::ranges::minmax(plain);
    const auto [low, high] = std::ranges::minmax(sharp);
    INFO("without sharpness " << plain_low << " to " << plain_high << ", with " << low << " to " << high);
    CHECK(high - low > plain_high - plain_low + 0.01);
    CHECK(low >= plain_low - (0.25 * (0.7518 - 0.5081)) - 0.004);
    CHECK(high <= plain_high + (0.25 * (0.7518 - 0.5081)) + 0.004);
  }
}

TEST_CASE("sharpness: the HDR variant drops the LINEAR pass and sharpens on PREOUTPUT", "[render][sharpen]") {
  const std::string hdr = encoded_sharpen("//!PARAM a\n//!HOOK LINEAR\nx\n//!HOOK SCALED\ny\n");
  CHECK(hdr == "//!PARAM a\n//!HOOK PREOUTPUT\ny\n");
  CHECK(encoded_sharpen("//!HOOK SCALED\n").empty());
}

}  // namespace
}  // namespace kirari::render
