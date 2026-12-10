// L'atténuation des flashs à l'affichage (render/flash_dim.h) sous libplacebo : le gain de chaque case
// appliqué en lumière linéaire, en SDR gamma comme en PQ, interpolé entre les cases. Lavapipe suffit ; sans
// appareil Vulkan, le test se saute.
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libplacebo/renderer.h>

#include "grade_gpu_support.h"
#include "render/flash_dim.h"

namespace kirari::render {
namespace {

using namespace gpu_test;

std::vector<std::uint16_t> flat(double code) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
  for (std::size_t i = 0; i < pixels.size(); ++i)
    pixels[i] = i % 4 == 3 ? std::uint16_t{0xFFFF} : static_cast<std::uint16_t>(std::lround(code * 65535.0));
  return pixels;
}

// L'image rendue telle quelle (SDR gamma 2,2 ou PQ), avec le hook.
std::vector<std::uint16_t> render(Gpu& gpu, const std::vector<std::uint16_t>& pixels, bool sdr,
                                  const pl_hook* hook) {
  pl_tex_params p{};
  p.w = kSide;
  p.h = kSide;
  p.format = pl_find_named_fmt(gpu.vk->gpu, "rgba16");
  p.sampleable = true;
  p.host_writable = true;
  p.initial_data = pixels.data();
  pl_tex source = pl_tex_create(gpu.vk->gpu, &p);
  p.initial_data = nullptr;
  p.renderable = true;
  p.host_readable = true;
  pl_tex target = pl_tex_create(gpu.vk->gpu, &p);
  const pl_frame image = frame_of(source, sdr);
  const pl_frame out = frame_of(target, sdr);
  pl_render_params params = pl_render_default_params;
  params.dither_params = nullptr;
  params.peak_detect_params = nullptr;
  params.hooks = &hook;
  params.num_hooks = hook != nullptr ? 1 : 0;
  REQUIRE(pl_render_image(gpu.renderer, &image, &out, &params));
  std::vector<std::uint16_t> result(pixels.size());
  pl_tex_transfer_params d{};
  d.tex = target;
  d.ptr = result.data();
  REQUIRE(pl_tex_download(gpu.vk->gpu, &d));
  pl_tex_destroy(gpu.vk->gpu, &source);
  pl_tex_destroy(gpu.vk->gpu, &target);
  return result;
}

double code_at(const std::vector<std::uint16_t>& pixels, int x, int y) {
  return pixels[(static_cast<std::size_t>(y) * kSide + static_cast<std::size_t>(x)) * 4] / 65535.0;
}

}  // namespace

TEST_CASE("flashs : en SDR, chaque case baisse de son gain en lumière linéaire", "[render][gpu][flash]") {
  Gpu gpu;
  require_device(gpu);
  FlashDimHook hook;
  const std::array gains{1.0F, 0.25F};
  const pl_hook* h = hook.hook_for(2, 1, gains);
  REQUIRE(h != nullptr);
  const std::vector<std::uint16_t> out = render(gpu, flat(0.6), true, h);
  CHECK(hook.applied() == 1);
  CHECK(hook.failed() == 0);
  const double dimmed = std::pow(std::pow(0.6, 2.2) * 0.25, 1.0 / 2.2);
  CHECK(code_at(out, 8, 100) == Catch::Approx(0.6).margin(0.004));       // case gardée
  CHECK(code_at(out, 247, 100) == Catch::Approx(dimmed).margin(0.004));  // case atténuée
  const double middle = code_at(out, kSide / 2, 100);  // entre les deux : ni l'un ni l'autre
  CHECK(middle < 0.6 - 0.01);
  CHECK(middle > dimmed + 0.01);
}

TEST_CASE("flashs : en PQ, le gain s'applique aux nits", "[render][gpu][flash]") {
  Gpu gpu;
  require_device(gpu);
  FlashDimHook hook;
  const std::array gains{0.25F};
  const std::vector<std::uint16_t> out =
      render(gpu, flat(nits_to_pq(400.0)), false, hook.hook_for(1, 1, gains));
  CHECK(hook.applied() == 1);
  CHECK(pq_to_nits(code_at(out, 128, 128)) == Catch::Approx(100.0).epsilon(0.02));
}

TEST_CASE("flashs : rien à poser sans gain sous 1, ni pour une grille trop grande", "[render][flash]") {
  FlashDimHook hook;
  const std::array ones{1.0F, 1.0F};
  CHECK(hook.hook_for(2, 1, ones) == nullptr);
  const std::vector<float> big(static_cast<std::size_t>(kFlashDimMaxCells) + 1, 0.5F);
  CHECK(hook.hook_for(kFlashDimMaxCells + 1, 1, big) == nullptr);
  const std::array short_gains{0.5F};
  CHECK(hook.hook_for(2, 1, short_gains) == nullptr);
}

}  // namespace kirari::render
