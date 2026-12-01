#pragma once

#include <libplacebo/shaders/dithering.h>

#include "export-dither-probe.h"

namespace kirari::app::play::export_dither_probe {

// Un rendu témoin hors produit. La texture du ring et le rendu livré restent inchangés.
inline bool control(pl_log log, pl_gpu gpu, const pl_frame& image, const pl_frame& production,
                    const pl_render_params& params, std::int64_t pts) {
  if (image.num_planes != 1 || production.num_planes != 3 || production.repr.bits.color_depth != 10 ||
      params.num_hooks != 0 || !params.dither_params || params.error_diffusion)
    return false;
  const auto label = [pts](const char* kind) {
    std::array<char, 28> out{};
    std::snprintf(out.data(), out.size(), "%lld-%s", static_cast<long long>(pts), kind);
    return out;
  };
  const pl_dither_params& dither = *params.dither_params;
  std::fprintf(
      stderr,
      "DITHER-CONTROL args pts=%lld rgb=%d/%d/%d/%d yuv=%d/%d/%d/%d bits=%d/%d/%d "
      "dither=%d/%d/%d rgb_fmt=%s yuv_fmt=%s u_shift=%.9g/%.9g\n",
      static_cast<long long>(pts), static_cast<int>(image.color.primaries),
      static_cast<int>(image.color.transfer), static_cast<int>(image.repr.sys),
      static_cast<int>(image.repr.levels), static_cast<int>(production.color.primaries),
      static_cast<int>(production.color.transfer), static_cast<int>(production.repr.sys),
      static_cast<int>(production.repr.levels), production.repr.bits.sample_depth,
      production.repr.bits.color_depth, production.repr.bits.bit_shift, static_cast<int>(dither.method),
      dither.lut_size, static_cast<int>(dither.temporal), image.planes[0].texture->params.format->name,
      production.planes[0].texture->params.format->name, static_cast<double>(production.planes[1].shift_x),
      static_cast<double>(production.planes[1].shift_y));
  const pl_tex src = image.planes[0].texture;
  if (!hash_rgb(log, gpu, src, label("rgb-before").data())) return false;
  Yuv real, disabled;
  if (!capture(gpu, production, label("prod").data(), real)) return false;
  pl_frame target = production;
  pl_renderer renderer = pl_renderer_create(log, gpu);
  std::array<pl_tex, 3> scratch{};
  for (std::size_t p = 0; p < scratch.size(); ++p) {
    scratch[p] = pl_tex_create(gpu, &production.planes[p].texture->params);
    target.planes[p].texture = scratch[p];
  }
  pl_render_params no_dither = params;
  no_dither.dither_params = nullptr;
  const bool ok = renderer && std::ranges::all_of(scratch, [](pl_tex tex) { return tex != nullptr; }) &&
                  pl_render_image(renderer, &image, &target, &no_dither) &&
                  capture(gpu, target, label("disabled").data(), disabled) &&
                  hash_rgb(log, gpu, src, label("rgb-after").data());
  pl_gpu_finish(gpu);
  pl_renderer_destroy(&renderer);
  for (pl_tex& tex : scratch) pl_tex_destroy(gpu, &tex);
  if (!ok) return false;
  measure(label("prod-disabled").data(), real, disabled);
  const int x = pts == 605000 ? 1987 : pts == 730000 ? 1562 : -1;
  const int y = pts == 605000 ? 922 : 975;
  if (x >= 0) {
    const auto i = static_cast<std::size_t>(y) * 3840 + static_cast<std::size_t>(x);
    std::fprintf(stderr, "DITHER-CONTROL point pts=%lld x=%d y=%d prod=%u disabled=%u\n",
                 static_cast<long long>(pts), x, y, static_cast<unsigned>(real[0][i]),
                 static_cast<unsigned>(disabled[0][i]));
  }
  return true;
}

}  // namespace kirari::app::play::export_dither_probe
