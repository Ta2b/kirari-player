// The GPU time of each pass that grades and shows a 4K image, by libplacebo's own timers: the source graded
// before the warp, straight through the grade and through a renderer, then the composition of a shown image.
// Measurements only, without a bound.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "grade_chain_support.h"
#include "render/grade_params.h"

namespace {

using namespace kirari::render;
using namespace kirari::render::gpu_test;

constexpr int kW = 3840;
constexpr int kH = 2160;

// A drawing's levels: flat areas of 64 pixels, a slope across the image and two codes of grain. A flat image
// would compress in memory and keep one branch everywhere.
std::vector<std::uint16_t> drawing() {
  std::vector<std::uint16_t> px(static_cast<std::size_t>(kW) * kH * 4);
  std::uint32_t seed = 1;
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      const auto cell = static_cast<std::uint32_t>((x / 64) * 7919 + (y / 64) * 104729);
      seed = seed * 1664525U + 1013904223U;
      const std::size_t at = (static_cast<std::size_t>(y) * kW + static_cast<std::size_t>(x)) * 4;
      for (std::size_t c = 0; c < 3; ++c) {
        const std::uint32_t flat = (cell * (static_cast<std::uint32_t>(c) * 31U + 17U)) % 52000U;
        px[at + c] = static_cast<std::uint16_t>(flat + static_cast<std::uint32_t>(x) + (seed >> 23U) + 4000U);
      }
      px[at + 3] = 65535;
    }
  }
  return px;
}

// Nanoseconds and calls of each pass, by its shader's description.
struct Times {
  std::map<std::pair<int, std::string>, std::pair<double, int>> passes;
  int frames = 0;
  bool on = false;
  void note(int index, const pl_dispatch_info& pass) {
    if (!on) return;
    auto& [ns, calls] = passes[{index, pass.shader->description}];
    ns += static_cast<double>(pass.last);
    ++calls;
  }
  void print(const char* what) const {
    double total = 0.0;
    for (const auto& [name, time] : passes) total += time.first;
    std::printf("== %s: %.3f ms on the GPU\n", what, total / 1e6 / frames);
    for (const auto& [name, time] : passes)
      std::printf("   %2d %7.3f ms  %s\n", name.first, time.first / 1e6 / frames,
                  name.second.substr(0, 110).c_str());
  }
};

struct Images {
  pl_gpu gpu;
  pl_tex in = nullptr;
  pl_tex out = nullptr;
  Images(pl_gpu g, const char* in_format, const char* out_format, const void* data) : gpu(g) {
    pl_tex_params tp{};
    tp.w = kW;
    tp.h = kH;
    tp.format = pl_find_named_fmt(g, in_format);
    tp.sampleable = true;
    tp.storable = true;
    tp.host_writable = data != nullptr;
    tp.renderable = true;
    tp.initial_data = data;
    in = pl_tex_create(g, &tp);
    tp.initial_data = nullptr;
    tp.host_writable = false;
    tp.format = pl_find_named_fmt(g, out_format);
    out = pl_tex_create(g, &tp);
    REQUIRE(in != nullptr);
    REQUIRE(out != nullptr);
  }
  Images(const Images&) = delete;
  Images& operator=(const Images&) = delete;
  Images(Images&&) = delete;
  Images& operator=(Images&&) = delete;
  ~Images() {
    pl_tex_destroy(gpu, &in);
    pl_tex_destroy(gpu, &out);
  }
};

void run(Gpu& gpu, const pl_frame& image, const pl_frame& target, pl_render_params render, const char* what) {
  Times times;
  render.info_priv = &times;
  render.info_callback = [](void* priv, const pl_render_info* info) {
    if (info->pass != nullptr) static_cast<Times*>(priv)->note(info->index, *info->pass);
  };
  constexpr int kWarm = 12;
  constexpr int kFrames = 60;
  for (int i = 0; i < kWarm + kFrames; ++i) {
    times.on = i >= kWarm;
    REQUIRE(pl_render_image(gpu.renderer, &image, &target, &render));
    pl_gpu_finish(gpu.vk->gpu);  // one at a time: libplacebo reads a pass's timer at its next run
  }
  times.frames = kFrames;
  times.print(what);
  CHECK(pl_renderer_get_errors(gpu.renderer).errors == PL_RENDER_ERR_NONE);
}

// The same without a renderer; `before`: called ahead of each image.
void draw(Gpu& gpu, pl_tex in, pl_tex out, const char* what, const std::function<void(int)>& before = {}) {
  Times times;
  pl_dispatch_callback(gpu.dispatch, &times, [](void* priv, const pl_dispatch_info* pass) {
    static_cast<Times*>(priv)->note(0, *pass);
  });
  constexpr int kWarm = 12;
  constexpr int kFrames = 60;
  for (int i = 0; i < kWarm + kFrames; ++i) {
    times.on = i >= kWarm;
    if (before) before(i);
    pl_dispatch_reset_frame(gpu.dispatch);
    REQUIRE(gpu.grade->draw(gpu.dispatch, in, out));
    pl_gpu_finish(gpu.vk->gpu);
  }
  pl_dispatch_callback(gpu.dispatch, nullptr, nullptr);
  times.frames = kFrames;
  times.print(what);
}

TEST_CASE("measure: each pass of a 4K source graded before the warp", "[.measure][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  std::printf("%s\n", gpu.vk->gpu->glsl.compute ? "compute" : "no compute");
  const Pile pile(0, 0, true);
  const std::vector<std::uint16_t> source = drawing();
  const Images images(gpu.vk->gpu, "rgba16", "rgba16", source.data());
  pl_frame image = frame_of(images.in, false);
  image.color = pl_color_space{};
  image.color.primaries = PL_COLOR_PRIM_BT_709;
  image.color.transfer = PL_COLOR_TRC_BT_1886;
  const auto grade = [&](const char* what, bool look, bool black, bool sdr) {
    gpu.grade.emplace(std::move(*Grade::create(gpu.vk->gpu)));
    GradeParams params = player_params(1000.0);
    params.white_level = 0.40;
    params.an_gamut = 1.0;
    params.an_vivid = true;
    params.shadows = 0.5;
    if (look) {
      set_player_output(gpu, pile, 1000.0);
      params.look_mixes = pile.mixes;
    } else if (!sdr) {
      gpu.grade->set_kwin_match(Grade::KwinMatch{.reference = 203.0, .peak = 1000.0});
    }
    if (black) {
      params.black_lo = 0.002;
      params.black_hi = 0.05;
    }
    if (sdr) sdr_tonemap(params);
    gpu.grade->set_params(params);
    pl_render_params render = pl_render_default_params;
    render.dither_params = nullptr;
    const auto hooks = gpu.grade->hooks();
    render.hooks = hooks.data();
    render.num_hooks = static_cast<int>(hooks.size());
    const pl_frame target = frame_of(images.out, sdr);
    std::printf("-- %s\n", what);
    run(gpu, image, target, render, "through a renderer");
    REQUIRE(gpu.grade->takes(image.color, target.color));
    draw(gpu, images.in, images.out, "straight");
    if (!look) return;
    draw(gpu, images.in, images.out, "straight, its table filled at each image (a slider that moves)",
         [&](int i) {
           params.look_mixes[12] = 0.5 + 0.001 * i;
           gpu.grade->set_params(params);
         });
  };
  grade("HDR, look, no true black", true, false, false);
  grade("HDR, look, true black", true, true, false);
  grade("HDR, no look", false, false, false);
  grade("SDR", false, false, true);
}

TEST_CASE("measure: the composition of a shown 4K image", "[.measure][gpu]") {
  Gpu gpu;
  require_device(gpu);
  const std::vector<std::uint16_t> source = drawing();
  for (const char* format : {"rgba16", "rgb10a2"}) {
    const bool wide = std::string(format) == "rgba16";
    std::vector<std::uint32_t> ten;
    if (!wide) {
      ten.resize(static_cast<std::size_t>(kW) * kH);
      for (std::size_t i = 0; i < ten.size(); ++i)
        ten[i] = (static_cast<std::uint32_t>(source[4 * i]) >> 6U) |
                 ((static_cast<std::uint32_t>(source[4 * i + 1]) >> 6U) << 10U) |
                 ((static_cast<std::uint32_t>(source[4 * i + 2]) >> 6U) << 20U) | (3U << 30U);
    }
    const Images images(
        gpu.vk->gpu, format, "rgb10a2",
        wide ? static_cast<const void*>(source.data()) : static_cast<const void*>(ten.data()));
    // Like a frame graded before the warp: in the output's own space, without a peak to measure.
    pl_render_params render = pl_render_default_params;
    render.peak_detect_params = nullptr;
    run(gpu, frame_of(images.in, false), frame_of(images.out, false), render,
        wide ? "RGBA16 to RGB10A2, default" : "RGB10A2 to RGB10A2, default");
    render.dither_params = nullptr;
    run(gpu, frame_of(images.in, false), frame_of(images.out, false), render,
        wide ? "RGBA16 to RGB10A2, no dithering" : "RGB10A2 to RGB10A2, no dithering");
    run(gpu, frame_of(images.in, false), frame_of(images.out, false), pl_render_fast_params,
        wide ? "RGBA16 to RGB10A2, fast" : "RGB10A2 to RGB10A2, fast");
  }
}

}  // namespace
