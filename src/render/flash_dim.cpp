// L'atténuation des flashs dangereux à l'affichage (flash_dim.h) : l'image lue, linéarisée, multipliée par le
// gain interpolé de sa case, puis rendue à son transfert.
#include "render/flash_dim.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <format>
#include <string>

#include <libplacebo/dispatch.h>
#include <libplacebo/shaders/colorspace.h>

namespace kirari::render {
namespace {

// Le gain d'un point : bilinéaire entre les centres des cases, borné aux cases du bord.
constexpr const char* kGain = R"(
float kirari_dim_at(vec2 uv) {
  vec2 cell = uv * vec2(kirari_dim_w, kirari_dim_h) - vec2(0.5);
  ivec2 i = ivec2(floor(cell));
  vec2 f = cell - floor(cell);
  ivec2 hi = ivec2(kirari_dim_w - 1, kirari_dim_h - 1);
  ivec2 a = clamp(i, ivec2(0), hi);
  ivec2 b = clamp(i + ivec2(1), ivec2(0), hi);
  float g00 = kirari_dim[a.y * kirari_dim_w + a.x];
  float g10 = kirari_dim[a.y * kirari_dim_w + b.x];
  float g01 = kirari_dim[b.y * kirari_dim_w + a.x];
  float g11 = kirari_dim[b.y * kirari_dim_w + b.x];
  return mix(mix(g00, g10, f.x), mix(g01, g11, f.x), f.y);
}
)";

std::uint64_t hash_of(int w, int h, std::span<const float> gains) {
  constexpr std::uint64_t kBasis = 14695981039346656037U;
  constexpr std::uint64_t kPrime = 1099511628211U;
  std::uint64_t hash = kBasis ^ ((static_cast<std::uint64_t>(w) << 8U) | static_cast<std::uint64_t>(h));
  for (const float gain : gains) {
    hash ^= std::uint64_t{std::bit_cast<std::uint32_t>(gain)};
    hash *= kPrime;
  }
  return hash;
}

}  // namespace

const pl_hook* FlashDimHook::hook_for(int w, int h, std::span<const float> gains) {
  if (w <= 0 || h <= 0 || w * h > kFlashDimMaxCells ||
      gains.size() != static_cast<std::size_t>(w) * static_cast<std::size_t>(h))
    return nullptr;
  if (std::ranges::none_of(gains, [](float g) { return g < 0.999F; })) return nullptr;
  w_ = w;
  h_ = h;
  gains_.fill(1.0F);
  for (std::size_t i = 0; i < gains.size(); ++i) gains_.at(i) = std::clamp(gains[i], 0.0F, 1.0F);
  hook_.stages = PL_HOOK_RGB;
  hook_.input = PL_HOOK_SIG_TEX;
  hook_.priv = this;
  hook_.hook = &FlashDimHook::run;
  // La signature suit les gains : une image gardée par libplacebo (le mélange d'images) ne reprend pas le
  // rendu d'autres gains.
  hook_.signature = hash_of(w, h, gains);
  return &hook_;
}

pl_hook_res FlashDimHook::run(void* priv, const pl_hook_params* params) {
  return static_cast<FlashDimHook*>(priv)->apply(*params);
}

pl_hook_res FlashDimHook::apply(const pl_hook_params& params) {
  pl_hook_res failed{};
  failed.failed = true;
  const pl_tex in = params.tex;
  const int ow = in->params.w;
  const int oh = in->params.h;
  pl_tex out = params.get_tex(params.priv, ow, oh);
  if (out == nullptr) {
    ++failed_;
    return failed;
  }
  pl_shader_desc source{};
  source.desc.name = "kirari_dim_src";
  source.desc.type = PL_DESC_SAMPLED_TEX;
  source.binding.object = in;
  source.binding.sample_mode = PL_TEX_SAMPLE_NEAREST;
  source.binding.address_mode = PL_TEX_ADDRESS_CLAMP;

  pl_shader sh = pl_dispatch_begin(params.dispatch);
  // 1. Le point lu tel quel.
  pl_custom_shader read{};
  read.body =
      "ivec2 kirari_p = ivec2(gl_GlobalInvocationID.xy);\n"
      "color = texelFetch(kirari_dim_src, kirari_p, 0);\n";
  read.description = "flashs : lecture";
  read.input = PL_SHADER_SIG_NONE;
  read.output = PL_SHADER_SIG_COLOR;
  read.descriptors = &source;
  read.num_descriptors = 1;
  read.compute = true;
  read.compute_group_size[0] = 16;
  read.compute_group_size[1] = 16;
  read.output_w = ow;
  read.output_h = oh;
  if (!pl_shader_custom(sh, &read)) {
    pl_dispatch_abort(params.dispatch, &sh);
    ++failed_;
    return failed;
  }
  // 2. En lumière linéaire, le gain de sa case.
  pl_shader_linearize(sh, &params.color);
  pl_var dim = pl_var_float("kirari_dim");
  dim.dim_a = kFlashDimMaxCells;
  const pl_var dim_w = pl_var_int("kirari_dim_w");
  const pl_var dim_h = pl_var_int("kirari_dim_h");
  const std::array<pl_shader_var, 3> vars{pl_shader_var{.var = dim, .data = gains_.data(), .dynamic = true},
                                          pl_shader_var{.var = dim_w, .data = &w_, .dynamic = true},
                                          pl_shader_var{.var = dim_h, .data = &h_, .dynamic = true}};
  // Le point dans le cadre de l'image (params.rect, en points de la texture).
  const pl_rect2df& r = params.rect;
  const float rw = std::max(r.x1 - r.x0, 1.0F);
  const float rh = std::max(r.y1 - r.y0, 1.0F);
  const std::string gain_body = std::format(
      "vec2 kirari_uv = (vec2(gl_GlobalInvocationID.xy) + vec2(0.5) - vec2({:.6f}, {:.6f})) / vec2({:.6f}, "
      "{:.6f});\n"
      "color.rgb *= kirari_dim_at(clamp(kirari_uv, vec2(0.0), vec2(1.0)));\n",
      r.x0, r.y0, rw, rh);
  pl_custom_shader gain{};
  gain.header = kGain;
  gain.body = gain_body.c_str();
  gain.description = "flashs : atténuation";
  gain.input = PL_SHADER_SIG_COLOR;
  gain.output = PL_SHADER_SIG_COLOR;
  gain.variables = vars.data();
  gain.num_variables = static_cast<int>(vars.size());
  if (!pl_shader_custom(sh, &gain)) {
    pl_dispatch_abort(params.dispatch, &sh);
    ++failed_;
    return failed;
  }
  // 3. Rendu à son transfert.
  pl_shader_delinearize(sh, &params.color);
  pl_dispatch_params run{};
  run.shader = &sh;
  run.target = out;
  if (!pl_dispatch_finish(params.dispatch, &run)) {
    ++failed_;
    return failed;
  }
  ++applied_;
  pl_hook_res res{};
  res.output = PL_HOOK_SIG_TEX;
  res.tex = out;
  res.repr = params.repr;
  res.color = params.color;
  res.components = params.components;
  res.rect = params.rect;
  return res;
}

}  // namespace kirari::render
