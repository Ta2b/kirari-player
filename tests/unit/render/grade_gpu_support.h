// The tools of the GPU grade tests (grade_gpu_test.cpp, grade_gpu_local_test.cpp): a windowless Vulkan,
// synthetic images in PQ BT.2020 or SDR, and their pass through the grade hooks.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <libplacebo/log.h>
#include <libplacebo/renderer.h>
#include <libplacebo/vulkan.h>

#include "core/dynamic_library.h"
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

// Validation layer errors, which libplacebo logs as "vk …" (vk_dbg_utils_cb).
inline void on_placebo_log(void* /*priv*/, pl_log_level level, const char* message) {
  if (message == nullptr) return;
  const std::string_view text(message);
  if ((level == PL_LOG_ERR || level == PL_LOG_FATAL) && text.starts_with("vk ")) {
    kirari::test::note_validation_error(text);
  }
}

inline bool has_validation_layer(const pl_vk_inst_t& inst) {
  for (int i = 0; i < inst.num_layers; ++i) {
    if (std::strcmp(inst.layers[i], "VK_LAYER_KHRONOS_validation") == 0) return true;
  }
  return false;
}

// A windowless Vulkan GPU, its renderer and the grade. The Vulkan loader's vkGetInstanceProcAddr, given to
// pl_vk_inst_create as the player does (placebo_open.cpp): the vcpkg port of libplacebo, on Windows, is built
// without a link to the loader (-Dvk-proc-addr=disabled), and without it the instance fails; all render tests
// were then skipped, even on a PC with a GPU. Elsewhere, nullptr: libplacebo takes the loader it is linked
// against.
inline PFN_vkGetInstanceProcAddr vulkan_loader() {
#if defined(_WIN32)
  static const auto library = kirari::DynamicLibrary::open_system("vulkan-1.dll");
  if (!library) return nullptr;
  const auto entry =
      library->symbol<std::remove_pointer_t<PFN_vkGetInstanceProcAddr>>("vkGetInstanceProcAddr");
  return entry ? *entry : nullptr;
#else
  return nullptr;
#endif
}

struct Gpu {
  pl_log log = nullptr;
  pl_vk_inst inst = nullptr;
  pl_vulkan vk = nullptr;
  pl_renderer renderer = nullptr;
  std::optional<Grade> grade;
  bool layer_missing = false;  // requested (on or require mode) and missing
  Gpu() {
    pl_log_params log_params{};
    log_params.log_cb = on_placebo_log;
    log_params.log_level = PL_LOG_WARN;
    log = pl_log_create(PL_API_VER, &log_params);
    const kirari::test::ValidationMode mode = kirari::test::validation_mode();
    pl_vk_inst_params inst_params{};
    inst_params.get_proc_addr = vulkan_loader();
    inst_params.debug = mode != kirari::test::ValidationMode::Off;
    inst = pl_vk_inst_create(log, &inst_params);
    if (inst == nullptr) return;
    if (inst_params.debug && !has_validation_layer(*inst)) {
      layer_missing = true;
      if (mode != kirari::test::ValidationMode::Require)
        kirari::test::warn_without_layer("libplacebo ne la trouve pas");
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
    if (auto created = Grade::create(vk->gpu)) grade.emplace(std::move(*created));
  }
  Gpu(const Gpu&) = delete;
  Gpu& operator=(const Gpu&) = delete;
  Gpu(Gpu&&) = delete;
  Gpu& operator=(Gpu&&) = delete;
  ~Gpu() {
    grade.reset();
    pl_renderer_destroy(&renderer);
    pl_vulkan_destroy(&vk);
    pl_vk_inst_destroy(&inst);
    pl_log_destroy(&log);
  }
};

// Skips without a device; fails when the validation layer is required and missing.
inline void require_device(const Gpu& gpu) {
  if (gpu.layer_missing && kirari::test::validation_mode() == kirari::test::ValidationMode::Require) {
    FAIL("couche de validation Vulkan exigée (KIRARI_TEST_VULKAN_VALIDATION=require) et absente");
  }
  if (gpu.vk == nullptr) SKIP("pas d'appareil Vulkan");
}

// The tests' SDR output: BT.709, gamma 2.2 (that of an SDR display under libplacebo).
inline pl_color_space sdr_space() {
  pl_color_space space{};
  space.primaries = PL_COLOR_PRIM_BT_709;
  space.transfer = PL_COLOR_TRC_GAMMA22;
  return space;
}

inline pl_frame frame_of(pl_tex tex, bool sdr) {
  pl_frame frame{};
  frame.num_planes = 1;
  frame.planes[0].texture = tex;
  frame.planes[0].components = 4;
  for (int c = 0; c < 4; ++c) frame.planes[0].component_mapping[c] = c;
  frame.repr = pl_color_repr_rgb;
  frame.color = pl_color_space_hdr10;
  frame.color.hdr.max_luma = static_cast<float>(kPeak);
  if (sdr) frame.color = sdr_space();
  frame.crop = {0, 0, kSide, kSide};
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

// The whole image passed through the grade: its 16-bit RGBA codes. look_only: the look hook alone, without
// the grade pass in front of it or the true black behind it (the LUT stack judged alone, on a PQ image).
inline std::vector<std::uint16_t> graded_image(Gpu& gpu, const std::vector<std::uint16_t>& source,
                                               const GradeParams& params, bool look_only = false) {
  const bool sdr = params.sdr_tm > 0.5;  // sdr_tm : cible SDR, grade en PQ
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
  pl_tex out = pl_tex_create(g, &tex_params);
  REQUIRE(in != nullptr);
  REQUIRE(out != nullptr);
  gpu.grade->set_params(params);
  pl_render_params render = pl_render_default_params;
  render.dither_params = nullptr;
  const std::span<const pl_hook* const> hooks =
      look_only ? gpu.grade->hooks().subspan(1, 1) : gpu.grade->hooks();
  render.hooks = hooks.data();
  render.num_hooks = static_cast<int>(hooks.size());
  const pl_frame image = frame_of(in, sdr);
  const pl_frame target = frame_of(out, sdr);
  REQUIRE(pl_render_image(gpu.renderer, &image, &target, &render));
  // A hook refused by libplacebo is dropped for the whole life of the renderer, without failing the render:
  // the effects mask pass thus only held for the first frame (green view on a PC).
  CHECK(pl_renderer_get_errors(gpu.renderer).errors == PL_RENDER_ERR_NONE);
  std::vector<std::uint16_t> pixels(source.size());
  pl_tex_transfer_params download{};
  download.tex = out;
  download.ptr = pixels.data();
  REQUIRE(pl_tex_download(g, &download));
  pl_tex_destroy(g, &in);
  pl_tex_destroy(g, &out);
  return pixels;
}

// The ramp passed through the grade: the codes of R, G and B along the middle row.
inline std::vector<Rgb> graded_codes(Gpu& gpu, const std::vector<std::uint16_t>& source,
                                     const GradeParams& params, bool look_only = false) {
  const std::vector<std::uint16_t> pixels = graded_image(gpu, source, params, look_only);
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

// The look alone on a PQ image (graded_codes(..., true)), the stack read as SDR LUTs (look_pq at 0) at the
// 203-nit white. These tests used to go through an SDR output specific to the grade, which the player never
// played.
inline GradeParams look_neutral() {
  GradeParams p;
  p.look_white = 203.0;
  p.look_pq = 0.0;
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
