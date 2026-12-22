// AV1 grain resynthesis at display time; the contract is in film_grain.h.
#include "render/film_grain.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <optional>
#include <string>

#include <libplacebo/colorspace.h>
#include <libplacebo/dispatch.h>

#include "core/frame.h"

namespace kirari::render {

// --- Parameters ---

pl_film_grain_data film_grain_data(const Av1Grain& g, std::uint64_t salt) {
  pl_film_grain_data data{};
  data.type = PL_FILM_GRAIN_AV1;
  // An intermediate frame mixes its source's seed with its instant: fresh grain, with the same parameters.
  // libplacebo only reads the low 16 bits of the seed: they take the high ones of the product, which every
  // bit of the salt reaches.
  data.seed = g.seed ^ ((salt * 0x9E3779B97F4A7C15ULL) >> 48U);
  pl_av1_grain_data& a = data.params.av1;
  a.num_points_y = g.num_y_points;
  for (std::size_t i = 0; i < 14; ++i) std::ranges::copy(g.y_points[i], a.points_y[i]);
  a.chroma_scaling_from_luma = g.chroma_scaling_from_luma;
  for (std::size_t c = 0; c < 2; ++c) {
    a.num_points_uv[c] = g.num_uv_points[c];
    for (std::size_t i = 0; i < 10; ++i) std::ranges::copy(g.uv_points[c][i], a.points_uv[c][i]);
    std::ranges::copy(g.ar_coeffs_uv[c], a.ar_coeffs_uv[c]);
    a.uv_mult[c] = static_cast<std::int8_t>(g.uv_mult[c]);
    a.uv_mult_luma[c] = static_cast<std::int8_t>(g.uv_mult_luma[c]);
    a.uv_offset[c] = static_cast<std::int16_t>(g.uv_offset[c]);
  }
  a.scaling_shift = g.scaling_shift;
  a.ar_coeff_lag = g.ar_coeff_lag;
  std::ranges::copy(g.ar_coeffs_y, a.ar_coeffs_y);
  a.ar_coeff_shift = g.ar_coeff_shift;
  a.grain_scale_shift = g.grain_scale_shift;
  a.overlap = g.overlap;
  return data;
}

namespace {

// The source's YCbCr as a 16-bit decoder would have stored it (bit_depth-bit values, aligned high like P010);
// nothing for an RGB source, whose grain would be done on G, B and R.
std::optional<pl_color_repr> source_repr(const Av1Grain& g) {
  pl_color_repr repr{};
  switch (g.matrix) {
    case ColorMatrix::Bt601:
      repr.sys = PL_COLOR_SYSTEM_BT_601;
      break;
    case ColorMatrix::Bt709:
      repr.sys = PL_COLOR_SYSTEM_BT_709;
      break;
    case ColorMatrix::Bt2020Ncl:
      repr.sys = PL_COLOR_SYSTEM_BT_2020_NC;
      break;
    case ColorMatrix::Rgb:
      return std::nullopt;
  }
  repr.levels = g.range == ColorRange::Full ? PL_COLOR_LEVELS_FULL : PL_COLOR_LEVELS_LIMITED;
  const int depth = std::clamp(g.bit_depth, 8, 16);
  repr.bits = {.sample_depth = 16, .color_depth = depth, .bit_shift = 16 - depth};
  return repr;
}

// --- Pass text ---

// A 3 × 3 affine transform in GLSL, applied to v: rows as dot products, independent of mat3's column order.
std::string affine(const pl_transform3x3& t, const char* v) {
  std::string out = "vec3(";
  for (std::size_t i = 0; i < 3; ++i) {
    const auto& m = t.mat.m[i];
    out += std::format("{}dot(vec3({:.9g}, {:.9g}, {:.9g}), {}) + {:.9g}", i == 0 ? "" : ", ", m[0], m[1],
                       m[2], v, t.c[i]);
  }
  return out + ")";
}

pl_shader_desc sampled(const char* name, pl_tex tex) {
  pl_shader_desc desc{};
  desc.desc.name = name;
  desc.desc.type = PL_DESC_SAMPLED_TEX;
  desc.binding.object = tex;
  desc.binding.sample_mode = PL_TEX_SAMPLE_LINEAR;
  desc.binding.address_mode = PL_TEX_ADDRESS_CLAMP;
  return desc;
}

// The center of the output pixel, in the pass's texture coordinates: the bilinear read of an image twice as
// large averages its 2 × 2 pixels there.
constexpr const char* kCenter =
    "ivec2 kirari_p = ivec2(gl_GlobalInvocationID.xy);\n"
    "vec2 kirari_uv = (vec2(kirari_p) + vec2(0.5)) / vec2({}, {});\n";

// The difference upscaled by Catmull-Rom. In the ×2 test (film_grain_gpu_test.cpp), the image downscaled
// again deviates from the original grain by 28% of its strength, against 47% in bilinear, which softens it;
// nearest neighbor would keep it whole but in squares.
constexpr const char* kCubic = R"(
vec4 kirari_cr(float f) {
  float f2 = f * f;
  float f3 = f2 * f;
  return vec4(-0.5 * f3 + f2 - 0.5 * f, 1.5 * f3 - 2.5 * f2 + 1.0, -1.5 * f3 + 2.0 * f2 + 0.5 * f,
              0.5 * f3 - 0.5 * f2);
}
vec3 kirari_cubic(sampler2D t, vec2 uv) {
  ivec2 size = textureSize(t, 0);
  vec2 p = uv * vec2(size) - vec2(0.5);
  ivec2 i = ivec2(floor(p));
  vec2 f = p - floor(p);
  vec4 wx = kirari_cr(f.x);
  vec4 wy = kirari_cr(f.y);
  vec3 sum = vec3(0.0);
  for (int j = 0; j < 4; ++j) {
    for (int k = 0; k < 4; ++k) {
      ivec2 at = clamp(i + ivec2(k - 1, j - 1), ivec2(0), size - ivec2(1));
      sum += texelFetch(t, at, 0).rgb * wx[k] * wy[j];
    }
  }
  return sum;
}
)";

bool dispatch(pl_dispatch dp, pl_shader* sh, pl_tex target) {
  pl_dispatch_params run{};
  run.shader = sh;
  run.target = target;
  return pl_dispatch_finish(dp, &run);
}

// A custom pass on sh, then dispatched. Refused, the shader goes back to the pool (pl_dispatch_abort);
// pl_dispatch_finish releases it in every case.
bool dispatch_custom(pl_dispatch dp, pl_shader* sh, const pl_custom_shader& pass, pl_tex target) {
  if (!pl_shader_custom(*sh, &pass)) {
    pl_dispatch_abort(dp, sh);
    return false;
  }
  return dispatch(dp, sh, target);
}

}  // namespace

// --- Hook ---

FilmGrain::~FilmGrain() {
  if (state_ != nullptr) pl_shader_obj_destroy(&state_);
}

void FilmGrain::set_strength(double strength) {
  strength_ = std::clamp(strength, 0.0, 1.0);
}

const pl_hook* FilmGrain::hook_for(const Av1Grain* grain, std::uint64_t salt) {
  if (strength_ <= 0.0 || grain == nullptr || !grain_visible(*grain) || grain->width <= 0 ||
      grain->height <= 0 || !source_repr(*grain))
    return nullptr;
  grain_ = *grain;
  salt_ = salt;
  hook_.stages = PL_HOOK_RGB_INPUT;
  hook_.input = PL_HOOK_SIG_TEX;
  hook_.priv = this;
  hook_.hook = &FilmGrain::run;
  hook_.signature = 0x6b69726172696772ULL;  // "kirarigr"
  return &hook_;
}

pl_hook_res FilmGrain::run(void* priv, const pl_hook_params* params) {
  return static_cast<FilmGrain*>(priv)->apply(*params);
}

pl_hook_res FilmGrain::apply(const pl_hook_params& params) {
  pl_hook_res failed{};
  failed.failed = true;
  const pl_tex shown = params.tex;
  const int sw = grain_.width;
  const int sh_h = grain_.height;
  const int ow = shown->params.w;
  const int oh = shown->params.h;
  pl_tex ycc = params.get_tex(params.priv, sw, sh_h);
  pl_tex delta = params.get_tex(params.priv, sw, sh_h);
  pl_tex out = params.get_tex(params.priv, ow, oh);
  const std::optional<pl_color_repr> source = source_repr(grain_);
  if (ycc == nullptr || delta == nullptr || out == nullptr || !source) {
    ++failed_;
    return failed;
  }
  pl_color_repr repr = *source;
  pl_color_repr decode_repr = repr;
  const pl_transform3x3 decode = pl_color_repr_decode(&decode_repr, nullptr);
  pl_transform3x3 encode = decode;
  pl_transform3x3_invert(&encode);

  // 1. The shown image, downscaled to the source size, in texture YCbCr.
  const std::array<pl_shader_desc, 1> shown_desc{sampled("kirari_shown", shown)};
  const std::string down = std::format(kCenter, sw, sh_h) +
                           "vec3 kirari_rgb = textureLod(kirari_shown, kirari_uv, 0.0).rgb;\n"
                           "color = vec4(" +
                           affine(encode, "kirari_rgb") + ", 1.0);\n";
  pl_custom_shader pass{};
  pass.body = down.c_str();
  pass.description = "AV1 grain: source YCbCr";
  pass.input = PL_SHADER_SIG_NONE;
  pass.output = PL_SHADER_SIG_COLOR;
  pass.descriptors = shown_desc.data();
  pass.num_descriptors = 1;
  pass.compute = true;
  pass.compute_group_size[0] = 16;
  pass.compute_group_size[1] = 16;
  pass.output_w = sw;
  pass.output_h = sh_h;
  pl_shader sh = pl_dispatch_begin(params.dispatch);
  if (!dispatch_custom(params.dispatch, &sh, pass, ycc)) {
    ++failed_;
    return failed;
  }

  // 2. The grain on this YCbCr, then the difference in RGB: grained − clean, offset by 0.5 for an unsigned
  //    texture.
  pl_color_repr grained_repr = repr;
  pl_film_grain_params grain{};
  grain.data = film_grain_data(grain_, salt_);
  grain.tex = ycc;
  grain.repr = &grained_repr;
  grain.components = 3;
  grain.component_mapping[0] = PL_CHANNEL_Y;
  grain.component_mapping[1] = PL_CHANNEL_CB;
  grain.component_mapping[2] = PL_CHANNEL_CR;
  grain.component_mapping[3] = PL_CHANNEL_NONE;
  grain.luma_tex = ycc;
  grain.luma_comp = 0;
  sh = pl_dispatch_begin(params.dispatch);
  if (!pl_shader_film_grain(sh, &state_, &grain)) {
    pl_dispatch_abort(params.dispatch, &sh);
    ++failed_;
    return failed;
  }
  const pl_transform3x3 decode_grained = pl_color_repr_decode(&grained_repr, nullptr);
  const std::string diff = std::format(kCenter, sw, sh_h) +
                           "vec3 kirari_clean = textureLod(kirari_shown, kirari_uv, 0.0).rgb;\n"
                           "vec3 kirari_g = color.rgb;\n"
                           "color = vec4(" +
                           affine(decode_grained, "kirari_g") + " - kirari_clean + vec3(0.5), 1.0);\n";
  pl_custom_shader to_delta{};
  to_delta.body = diff.c_str();
  to_delta.description = "AV1 grain: RGB offset";
  to_delta.input = PL_SHADER_SIG_COLOR;
  to_delta.output = PL_SHADER_SIG_COLOR;
  to_delta.descriptors = shown_desc.data();
  to_delta.num_descriptors = 1;
  if (!dispatch_custom(params.dispatch, &sh, to_delta, delta)) {
    ++failed_;
    return failed;
  }

  // 3. The upscaled difference, added to the shown image.
  const std::array<pl_shader_desc, 2> add_desc{sampled("kirari_base", shown), sampled("kirari_delta", delta)};
  const std::string add =
      std::format(kCenter, ow, oh) +
      "vec4 kirari_base_px = texelFetch(kirari_base, kirari_p, 0);\n"
      "vec3 kirari_d = kirari_cubic(kirari_delta, kirari_uv) - vec3(0.5);\n" +
      std::format("color = vec4(kirari_base_px.rgb + {:.6f} * kirari_d, kirari_base_px.a);\n", strength_);
  pl_custom_shader add_pass{};
  add_pass.header = kCubic;
  add_pass.body = add.c_str();
  add_pass.description = "AV1 grain: added to the shown frame";
  add_pass.input = PL_SHADER_SIG_NONE;
  add_pass.output = PL_SHADER_SIG_COLOR;
  add_pass.descriptors = add_desc.data();
  add_pass.num_descriptors = 2;
  add_pass.compute = true;
  add_pass.compute_group_size[0] = 16;
  add_pass.compute_group_size[1] = 16;
  add_pass.output_w = ow;
  add_pass.output_h = oh;
  sh = pl_dispatch_begin(params.dispatch);
  if (!dispatch_custom(params.dispatch, &sh, add_pass, out)) {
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
