// The tools of the GPU grade tests (*_gpu_test.cpp, grade_gpu_anime_test.cpp): a windowless Vulkan,
// synthetic images in PQ BT.2020 or SDR, and their pass through the grade, as hooks or straight.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <libplacebo/dispatch.h>
#include <libplacebo/log.h>
#include <libplacebo/renderer.h>
#include <libplacebo/vulkan.h>

#include "../../support/vulkan_loader.h"
#include "render/grade.h"
#include "vulkan_validation.h"

namespace kirari::render::gpu_test {

inline constexpr int kSide = 256;
inline constexpr double kPeak = 1000.0;

inline double nits_to_pq(double nits) {
  const double q = std::pow(std::clamp(nits / 10000.0, 0.0, 1.0), 0.1593017578125);
  return std::pow((0.8359375 + 18.8515625 * q) / (1.0 + 18.6875 * q), 78.84375);
}

inline double pq_to_nits(double e) {
  const double p = std::pow(std::clamp(e, 0.0, 1.0), 1.0 / 78.84375);
  return 10000.0 * std::pow(std::max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578125);
}

// libplacebo's errors, printed: a shader it cannot compile otherwise only shows as a failed hook. Those of
// the validation layer, which it logs as "vk …" (vk_dbg_utils_cb), count as such.
inline void on_placebo_log(void* /*priv*/, pl_log_level level, const char* message) {
  if (message == nullptr || (level != PL_LOG_ERR && level != PL_LOG_FATAL)) return;
  const std::string_view text(message);
  std::fprintf(stderr, "libplacebo: %s\n", message);
  if (text.starts_with("vk ")) kirari::test::note_validation_error(text);
}

inline bool has_validation_layer(const pl_vk_inst_t& inst) {
  for (int i = 0; i < inst.num_layers; ++i) {
    if (std::strcmp(inst.layers[i], "VK_LAYER_KHRONOS_validation") == 0) return true;
  }
  return false;
}

// A windowless Vulkan GPU, its renderer and the grade; the instance takes the Vulkan loader as the player
// does (vulkan_loader.h).
struct Gpu {
  pl_log log = nullptr;
  pl_vk_inst inst = nullptr;
  pl_vulkan vk = nullptr;
  pl_renderer renderer = nullptr;
  pl_dispatch dispatch = nullptr;
  std::optional<Grade> grade;
  bool layer_missing = false;  // requested (on or require mode) and missing
  Gpu() {
    pl_log_params log_params{};
    log_params.log_cb = on_placebo_log;
    log_params.log_level = PL_LOG_WARN;
    log = pl_log_create(PL_API_VER, &log_params);
    const kirari::test::ValidationMode mode = kirari::test::validation_mode();
    pl_vk_inst_params inst_params{};
    inst_params.get_proc_addr = kirari::test::vulkan_loader();
    inst_params.debug = mode != kirari::test::ValidationMode::Off;
    inst = pl_vk_inst_create(log, &inst_params);
    if (inst == nullptr) return;
    if (inst_params.debug && !has_validation_layer(*inst)) {
      layer_missing = true;
      if (mode != kirari::test::ValidationMode::Require)
        kirari::test::warn_without_layer("libplacebo does not find it");
    }
    pl_vulkan_params params = pl_vulkan_default_params;
    params.instance = inst->instance;
    params.get_proc_addr = inst->get_proc_addr;
    params.allow_software = true;
    // A validation layer older than Vulkan 1.4 refuses VkPhysicalDeviceVulkan14Features in vkCreateDevice
    // (the CI's, header 275): under it, the device stays at 1.3, which is enough for the grade.
    if (inst_params.debug) params.max_api_version = VK_API_VERSION_1_3;
    vk = pl_vulkan_create(log, &params);
    if (vk == nullptr) return;
    renderer = pl_renderer_create(log, vk->gpu);
    dispatch = pl_dispatch_create(log, vk->gpu);
    if (auto created = Grade::create(vk->gpu)) grade.emplace(std::move(*created));
  }
  Gpu(const Gpu&) = delete;
  Gpu& operator=(const Gpu&) = delete;
  Gpu(Gpu&&) = delete;
  Gpu& operator=(Gpu&&) = delete;
  ~Gpu() {
    grade.reset();
    pl_renderer_destroy(&renderer);
    pl_dispatch_destroy(&dispatch);
    pl_vulkan_destroy(&vk);
    pl_vk_inst_destroy(&inst);
    pl_log_destroy(&log);
  }
};

// Skips without a device; fails when the validation layer is required and missing.
inline void require_device(const Gpu& gpu) {
  if (gpu.layer_missing && kirari::test::validation_mode() == kirari::test::ValidationMode::Require) {
    FAIL("Vulkan validation layer required (KIRARI_TEST_VULKAN_VALIDATION=require) and missing");
  }
  if (gpu.vk == nullptr) SKIP("no Vulkan device");
}

inline pl_color_space bt709_space(pl_color_transfer transfer) {
  pl_color_space space{};
  space.primaries = PL_COLOR_PRIM_BT_709;
  space.transfer = transfer;
  return space;
}

// The tests' SDR output: BT.709, gamma 2.2 (that of an SDR display under libplacebo).
inline pl_color_space sdr_space() {
  pl_color_space space{};
  space.primaries = PL_COLOR_PRIM_BT_709;
  space.transfer = PL_COLOR_TRC_GAMMA22;
  return space;
}

// The tests' HDR output, at the peak kPeak.
inline pl_color_space hdr_space() {
  pl_color_space space = pl_color_space_hdr10;
  space.hdr.max_luma = static_cast<float>(kPeak);
  return space;
}

// The whole texture, a kSide square in most tests.
inline pl_frame frame_of(pl_tex tex, bool sdr) {
  pl_frame frame{};
  frame.num_planes = 1;
  frame.planes[0].texture = tex;
  frame.planes[0].components = 4;
  for (int c = 0; c < 4; ++c) frame.planes[0].component_mapping[c] = c;
  frame.repr = pl_color_repr_rgb;
  frame.color = sdr ? sdr_space() : hdr_space();
  frame.crop = {0, 0, static_cast<float>(tex->params.w), static_cast<float>(tex->params.h)};
  return frame;
}

// Each row: a ramp from 0 to top nits on the R channel, G at green × R and B at blue × R.
inline std::vector<std::uint16_t> ramp(double top, double green, double blue) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
  for (int y = 0; y < kSide; ++y) {
    for (int x = 0; x < kSide; ++x) {
      const double r = top * (x + 1) / kSide;
      const std::array<double, 4> rgba{nits_to_pq(r), nits_to_pq(r * green), nits_to_pq(r * blue), 1.0};
      for (std::size_t c = 0; c < 4; ++c)
        pixels[(static_cast<std::size_t>(y) * kSide + static_cast<std::size_t>(x)) * 4 + c] =
            static_cast<std::uint16_t>(std::lround(rgba[c] * 65535.0));
    }
  }
  return pixels;
}

// The same in SDR codes: R from 0 to top, G at green × R and B at blue × R (codes, not light).
inline std::vector<std::uint16_t> sdr_ramp(double top, double green, double blue) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
  for (int y = 0; y < kSide; ++y) {
    for (int x = 0; x < kSide; ++x) {
      const double r = top * (x + 1) / kSide;
      const std::array<double, 4> rgba{r, r * green, r * blue, 1.0};
      for (std::size_t c = 0; c < 4; ++c)
        pixels[(static_cast<std::size_t>(y) * kSide + static_cast<std::size_t>(x)) * 4 + c] =
            static_cast<std::uint16_t>(std::lround(rgba[c] * 65535.0));
    }
  }
  return pixels;
}

using Rgb = std::array<double, 3>;

// An RGBA16 texture of these pixels, or an empty one the grade can write and the test read back.
inline pl_tex texture_of(pl_gpu gpu, int width, int height, const std::uint16_t* pixels) {
  pl_tex_params params{};
  params.w = width;
  params.h = height;
  params.format = pl_find_named_fmt(gpu, "rgba16");
  params.sampleable = pixels != nullptr;
  params.host_writable = pixels != nullptr;
  params.initial_data = pixels;
  params.renderable = pixels == nullptr;
  params.storable = pixels == nullptr;
  params.host_readable = pixels == nullptr;
  pl_tex tex = pl_tex_create(gpu, &params);
  REQUIRE(tex != nullptr);
  return tex;
}

inline std::vector<std::uint16_t> pixels_of(pl_gpu gpu, pl_tex tex) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(tex->params.w) *
                                    static_cast<std::size_t>(tex->params.h) * 4);
  pl_tex_transfer_params download{};
  download.tex = tex;
  download.ptr = pixels.data();
  REQUIRE(pl_tex_download(gpu, &download));
  return pixels;
}

// An image through a renderer and the grade's hooks, as the display does: its 16-bit RGBA codes.
inline std::vector<std::uint16_t> hooked_image(Gpu& gpu, const std::vector<std::uint16_t>& source,
                                               const GradeParams& params, const pl_color_space& from,
                                               const pl_color_space& to, int width = kSide,
                                               int height = kSide) {
  const pl_gpu g = gpu.vk->gpu;
  pl_tex in = texture_of(g, width, height, source.data());
  pl_tex out = texture_of(g, width, height, nullptr);
  gpu.grade->set_params(params);
  pl_render_params render = pl_render_default_params;
  render.dither_params = nullptr;
  const std::span<const pl_hook* const> hooks = gpu.grade->hooks();
  render.hooks = hooks.data();
  render.num_hooks = static_cast<int>(hooks.size());
  pl_frame image = frame_of(in, false);
  pl_frame target = frame_of(out, false);
  image.color = from;
  target.color = to;
  REQUIRE(pl_render_image(gpu.renderer, &image, &target, &render));
  // A hook refused by libplacebo is dropped for the whole life of the renderer, without failing the render:
  // the effects mask pass thus only held for the first frame (green view on a PC).
  CHECK(pl_renderer_get_errors(gpu.renderer).errors == PL_RENDER_ERR_NONE);
  CHECK_FALSE(gpu.grade->failed());
  std::vector<std::uint16_t> pixels = pixels_of(g, out);
  pl_tex_destroy(g, &in);
  pl_tex_destroy(g, &out);
  return pixels;
}

// The same straight through the grade's pass, as the grade before the warp does.
inline std::vector<std::uint16_t> drawn_image(Gpu& gpu, const std::vector<std::uint16_t>& source,
                                              const GradeParams& params, const pl_color_space& from,
                                              const pl_color_space& to, int width = kSide,
                                              int height = kSide) {
  const pl_gpu g = gpu.vk->gpu;
  pl_tex in = texture_of(g, width, height, source.data());
  pl_tex out = texture_of(g, width, height, nullptr);
  gpu.grade->set_params(params);
  REQUIRE(gpu.grade->takes(from, to));
  pl_dispatch_reset_frame(gpu.dispatch);
  REQUIRE(gpu.grade->draw(gpu.dispatch, in, out));
  CHECK_FALSE(gpu.grade->failed());
  std::vector<std::uint16_t> pixels = pixels_of(g, out);
  pl_tex_destroy(g, &in);
  pl_tex_destroy(g, &out);
  return pixels;
}

// An image already encoded for the output (PQ BT.2020, or SDR when params bring the grade back to it).
inline std::vector<std::uint16_t> graded_image(Gpu& gpu, const std::vector<std::uint16_t>& source,
                                               const GradeParams& params, int width = kSide,
                                               int height = kSide) {
  const pl_color_space space = params.sdr_tm > 0.5 ? sdr_space() : hdr_space();
  return hooked_image(gpu, source, params, space, space, width, height);
}

// The ramp passed through the grade: the codes of R, G and B along the middle row.
inline std::vector<Rgb> graded_codes(Gpu& gpu, const std::vector<std::uint16_t>& source,
                                     const GradeParams& params) {
  const std::vector<std::uint16_t> pixels = graded_image(gpu, source, params);
  std::vector<Rgb> line(kSide);
  const std::size_t row = static_cast<std::size_t>(kSide / 2) * kSide;
  for (std::size_t x = 0; x < line.size(); ++x)
    for (std::size_t c = 0; c < 3; ++c) line[x][c] = pixels[(row + x) * 4 + c] / 65535.0;
  return line;
}

// The PQ ramp passed through the grade: the nits of R, G and B along the middle row.
inline std::vector<Rgb> graded_rgb(Gpu& gpu, const std::vector<std::uint16_t>& source,
                                   const GradeParams& params) {
  std::vector<Rgb> line = graded_codes(gpu, source, params);
  for (Rgb& px : line)
    for (double& c : px) c = pq_to_nits(c);
  return line;
}

// The nits of R alone.
inline std::vector<double> graded(Gpu& gpu, const std::vector<std::uint16_t>& source,
                                  const GradeParams& params) {
  const std::vector<Rgb> line = graded_rgb(gpu, source, params);
  std::vector<double> red(line.size());
  std::ranges::transform(line, red.begin(), [](const Rgb& px) { return px[0]; });
  return red;
}

// Under these, the grade is its LUT stack alone: neither lift, nor deep blacks, nor compression. The stack's
// softened toe stays, below RGB 48 (4.3 nits).
inline GradeParams look_alone() {
  GradeParams p;
  p.adapt = 1.0;
  p.an_lift = 1.0;
  p.shadows = 0.0;
  p.peak = 10000.0;
  return p;
}

// A PQ BT.2020 ramp of SDR BT.709 colors: R from 0 to top (SDR code), G at green × R, B at blue × R, at gamma
// 2.2 and the 203-nit white, converted to BT.2020.
inline std::vector<std::uint16_t> pq_of_sdr_ramp(double top, double green, double blue) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
  for (int y = 0; y < kSide; ++y) {
    for (int x = 0; x < kSide; ++x) {
      const double r = top * (x + 1) / kSide;
      const std::array<double, 3> lin{203.0 * std::pow(r, 2.2), 203.0 * std::pow(r * green, 2.2),
                                      203.0 * std::pow(r * blue, 2.2)};
      const std::array<double, 4> rgba{
          nits_to_pq((0.6274040 * lin[0]) + (0.3292820 * lin[1]) + (0.0433136 * lin[2])),
          nits_to_pq((0.0690970 * lin[0]) + (0.9195400 * lin[1]) + (0.0113612 * lin[2])),
          nits_to_pq((0.0163916 * lin[0]) + (0.0880132 * lin[1]) + (0.8955950 * lin[2])), 1.0};
      for (std::size_t c = 0; c < 4; ++c)
        pixels[(static_cast<std::size_t>(y) * kSide + static_cast<std::size_t>(x)) * 4 + c] =
            static_cast<std::uint16_t>(std::lround(rgba[c] * 65535.0));
    }
  }
  return pixels;
}

// A pixel's saturation spread: (max − min) / max of its codes.
inline double saturation(const Rgb& px) {
  const double hi = std::max({px[0], px[1], px[2]});
  return hi > 0.0 ? (hi - std::min({px[0], px[1], px[2]})) / hi : 0.0;
}

// A uniform image at `nits` (PQ), like a scene filled with a single level.
inline std::vector<std::uint16_t> uniform(double nits) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
  const auto code = static_cast<std::uint16_t>(std::lround(nits_to_pq(nits) * 65535.0));
  for (std::size_t i = 0; i < pixels.size(); i += 4) {
    pixels[i] = pixels[i + 1] = pixels[i + 2] = code;
    pixels[i + 3] = 65535;
  }
  return pixels;
}

}  // namespace kirari::render::gpu_test
