#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

#include <libplacebo/dispatch.h>
#include <libplacebo/renderer.h>
#include <libplacebo/shaders/sampling.h>

extern "C" {
#include <libavutil/mem.h>
#include <libavutil/sha.h>
}

namespace kirari::app::play::export_dither_probe {

using Plane = std::vector<std::uint16_t>;
using Yuv = std::array<Plane, 3>;

inline bool download(pl_gpu gpu, pl_tex tex, Plane& out) {
  if (!tex || !tex->params.host_readable || tex->params.w <= 0 || tex->params.h <= 0 ||
      tex->params.format->texel_size % sizeof(Plane::value_type) != 0)
    return false;
  const auto pitch = static_cast<std::size_t>(tex->params.w) * tex->params.format->texel_size;
  out.resize(pitch / sizeof(Plane::value_type) * static_cast<std::size_t>(tex->params.h));
  pl_tex_transfer_params transfer{};
  transfer.tex = tex;
  transfer.row_pitch = pitch;
  transfer.ptr = out.data();
  return pl_tex_download(gpu, &transfer);
}

inline bool hash(const char* label, std::span<const std::uint16_t> data) {
  AVSHA* state = av_sha_alloc();
  if (!state) return false;
  if (av_sha_init(state, 256) != 0) {
    av_free(state);
    return false;
  }
  const auto bytes = std::as_bytes(data);
  av_sha_update(state, reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
  std::array<std::uint8_t, 32> digest{};
  av_sha_final(state, digest.data());
  av_free(state);
  std::array<char, 65> hex{};
  for (std::size_t i = 0; i < digest.size(); ++i)
    std::snprintf(hex.data() + 2 * i, 3, "%02x", static_cast<unsigned>(digest[i]));
  std::fprintf(stderr, "EXPORT-PROBE hash %s %zu %s\n", label, data.size(), hex.data());
  return true;
}

// Sonde de la même texture échantillonnée, sans conversion couleur ni modification du ring.
inline bool hash_rgb(pl_log log, pl_gpu gpu, pl_tex source, const char* label) {
  if (!source || !source->params.sampleable || source->params.format->type != PL_FMT_UNORM ||
      source->params.format->texel_size != 8)
    return false;
  pl_tex_params copy_params{};
  copy_params.w = source->params.w;
  copy_params.h = source->params.h;
  copy_params.format = source->params.format;
  copy_params.renderable = true;
  copy_params.host_readable = true;
  pl_tex copy = pl_tex_create(gpu, &copy_params);
  pl_dispatch dispatch = pl_dispatch_create(log, gpu);
  bool ok = false;
  if (copy && dispatch) {
    pl_shader shader = pl_dispatch_begin(dispatch);
    pl_sample_src sample{};
    sample.tex = source;
    if (shader && pl_shader_sample_nearest(shader, &sample)) {
      pl_dispatch_params params{};
      params.shader = &shader;
      params.target = copy;
      Plane raw;
      ok = pl_dispatch_finish(dispatch, &params) && download(gpu, copy, raw) && hash(label, raw);
    } else if (shader) {
      pl_dispatch_abort(dispatch, &shader);
    }
  }
  pl_dispatch_destroy(&dispatch);
  pl_tex_destroy(gpu, &copy);
  return ok;
}

inline bool capture(pl_gpu gpu, const pl_frame& frame, const char* label, Yuv& out) {
  constexpr std::array<const char*, 3> names = {"Y", "U", "V"};
  for (std::size_t p = 0; p < names.size(); ++p) {
    const pl_tex tex = frame.planes[p].texture;
    const int sub = p == 0 ? 1 : 2;
    if (!tex || tex->params.format->texel_size != sizeof(Plane::value_type) || tex->params.w != 3840 / sub ||
        tex->params.h != 2160 / sub || !download(gpu, tex, out[p]) ||
        std::ranges::any_of(out[p], [](std::uint16_t x) { return x > 1023; }))
      return false;
    std::array<char, 32> name{};
    std::snprintf(name.data(), name.size(), "%s-%s", label, names[p]);
    if (!hash(name.data(), out[p])) return false;
  }
  return true;
}

inline void measure(const char* label, const Yuv& a, const Yuv& b) {
  constexpr std::size_t kW = 3840, kBlock = 64, kRows = 2048;
  std::array<std::int64_t, kBlock * kBlock> phase{};
  for (std::size_t p = 0; p < a.size(); ++p) {
    std::uint64_t changed = 0, over_one = 0, square = 0;
    std::int64_t sum = 0;
    int peak = 0;
    for (std::size_t i = 0; i < a[p].size(); ++i) {
      const int delta = static_cast<int>(b[p][i]) - a[p][i];
      changed += delta != 0;
      over_one += std::abs(delta) > 1;
      peak = std::max(peak, std::abs(delta));
      square += static_cast<std::uint64_t>(delta * delta);
      sum += delta;
      if (p == 0 && i < kW * kRows) phase[(i / kW % kBlock) * kBlock + i % kBlock] += delta;
    }
    std::fprintf(stderr, "EXPORT-PROBE diff %s %zu %zu %llu %llu %d %lld %llu\n", label, p, a[p].size(),
                 static_cast<unsigned long long>(changed), static_cast<unsigned long long>(over_one), peak,
                 static_cast<long long>(sum), static_cast<unsigned long long>(square));
  }
  double mean = 0, square = 0;
  for (const auto raw : phase) {
    const auto x = static_cast<double>(raw) / (kW / kBlock * (kRows / kBlock));
    mean += x;
    square += x * x;
  }
  mean /= phase.size();
  std::fprintf(stderr, "EXPORT-PROBE phase64 %s %.9f\n", label,
               std::sqrt(std::max(0.0, square / phase.size() - mean * mean)));
}

inline bool run(pl_log log, pl_gpu gpu, const pl_frame& image, const pl_frame& production,
                const pl_render_params& params) {
  if (image.num_planes != 1 || production.num_planes != 3 || production.repr.bits.color_depth != 10 ||
      params.num_hooks != 0 || !params.dither_params)
    return false;
  const pl_tex source = image.planes[0].texture;
  if (!hash_rgb(log, gpu, source, "rgb-before")) return false;
  Yuv real, a0, a1, b0, b1;
  if (!capture(gpu, production, "prod", real)) return false;
  pl_renderer a = pl_renderer_create(log, gpu);
  pl_renderer b = pl_renderer_create(log, gpu);
  pl_frame target = production;
  std::array<pl_tex, 3> scratch{};
  for (std::size_t p = 0; p < scratch.size(); ++p) {
    const auto& original = production.planes[p].texture->params;
    scratch[p] = pl_tex_create(gpu, &original);
    target.planes[p].texture = scratch[p];
  }
  const auto save = [&](pl_renderer renderer, const char* label, Yuv& output) {
    return pl_render_image(renderer, &image, &target, &params) && capture(gpu, target, label, output);
  };
  const bool ok = a && b && std::ranges::all_of(scratch, [](pl_tex tex) { return tex != nullptr; }) &&
                  save(a, "a0", a0) && save(b, "b0", b0) && save(a, "a1", a1) && save(b, "b1", b1) &&
                  hash_rgb(log, gpu, source, "rgb-after");
  pl_gpu_finish(gpu);
  pl_renderer_destroy(&b);
  pl_renderer_destroy(&a);
  for (pl_tex& tex : scratch) pl_tex_destroy(gpu, &tex);
  if (!ok) return false;
  measure("a0-a1", a0, a1);
  measure("b0-b1", b0, b1);
  measure("a0-b0", a0, b0);
  measure("prod-a0", real, a0);
  return true;
}

}  // namespace kirari::app::play::export_dither_probe
