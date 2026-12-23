// Dimming of dangerous flashes at display time (flash_dim.h): the image read, linearized, multiplied by its
// cell's interpolated gain (for a graded frame, the one its grade makes of it), then returned to its
// transfer.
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

// A point's gain: bilinear between cell centers, clamped to the edge cells.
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

// The gain of a graded point (kirari_source and kirari_graded, grade_curve.h): what the grade gives the
// dimmed source over what it gave the source, on the luminance, the same on R, G and B. `light`: linear, 1 at
// 203 nits.
constexpr const char* kGradedGain = R"(
float kirari_graded_gain(vec3 light, float gain) {
  float nits = 203.0 * dot(light, vec3(0.2627, 0.6780, 0.0593));
  if (nits < 1e-4) return gain;
  float q = pow(min(nits / 10000.0, 1.0), 0.1593017578125);
  float code = pow((0.8359375 + 18.8515625 * q) / (1.0 + 18.6875 * q), 78.84375);
  code = kirari_graded(kirari_source(vec3(code)) * pow(gain, 1.0 / 2.2)).x;
  float p = pow(code, 1.0 / 78.84375);
  return 10000.0 * pow(max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 6.27739463) / nits;
}
)";

const std::string& graded_header() {
  static const std::string text =
      kGain + grade_curve_glsl([](std::size_t point) { return std::format("kirari_point[{}]", point); }) +
      kGradedGain;
  return text;
}

std::uint64_t hash_of(int w, int h, std::span<const float> gains, const std::optional<GradeCurve>& curve) {
  constexpr std::uint64_t kBasis = 14695981039346656037U;
  constexpr std::uint64_t kPrime = 1099511628211U;
  std::uint64_t hash = kBasis ^ ((static_cast<std::uint64_t>(w) << 8U) | static_cast<std::uint64_t>(h));
  const auto mix = [&hash](std::span<const float> values) {
    for (const float value : values) {
      hash ^= std::uint64_t{std::bit_cast<std::uint32_t>(value)};
      hash *= kPrime;
    }
  };
  mix(gains);
  if (curve) mix(curve->codes);
  return hash;
}

}  // namespace

const pl_hook* FlashDimHook::hook_for(int w, int h, std::span<const float> gains,
                                      const std::optional<GradeCurve>& graded) {
  if (w <= 0 || h <= 0 || w * h > kFlashDimMaxCells ||
      gains.size() != static_cast<std::size_t>(w) * static_cast<std::size_t>(h))
    return nullptr;
  if (std::ranges::none_of(gains, [](float g) { return g < 0.999F; })) return nullptr;
  w_ = w;
  h_ = h;
  gains_.fill(1.0F);
  for (std::size_t i = 0; i < gains.size(); ++i) gains_.at(i) = std::clamp(gains[i], 0.0F, 1.0F);
  curve_ = graded;
  hook_.stages = PL_HOOK_RGB;
  hook_.input = PL_HOOK_SIG_TEX;
  hook_.priv = this;
  hook_.hook = &FlashDimHook::run;
  // The signature follows the gains: an image kept by libplacebo (frame mixing) does not reuse a render with
  // other gains.
  hook_.signature = hash_of(w, h, gains, curve_);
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
  // 1. The point read as is.
  pl_custom_shader read{};
  read.body =
      "ivec2 kirari_p = ivec2(gl_GlobalInvocationID.xy);\n"
      "color = texelFetch(kirari_dim_src, kirari_p, 0);\n";
  read.description = "flashes: read";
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
  // 2. In linear light, its cell's gain.
  pl_shader_linearize(sh, &params.color);
  pl_var dim = pl_var_float("kirari_dim");
  dim.dim_a = kFlashDimMaxCells;
  const pl_var dim_w = pl_var_int("kirari_dim_w");
  const pl_var dim_h = pl_var_int("kirari_dim_h");
  pl_var points = pl_var_float("kirari_point");
  points.dim_a = static_cast<int>(GradeCurve::kPoints);
  const std::array<pl_shader_var, 4> vars{
      pl_shader_var{.var = dim, .data = gains_.data(), .dynamic = true},
      pl_shader_var{.var = dim_w, .data = &w_, .dynamic = true},
      pl_shader_var{.var = dim_h, .data = &h_, .dynamic = true},
      pl_shader_var{.var = points, .data = curve_ ? curve_->codes.data() : nullptr, .dynamic = true}};
  // The point in the image frame (params.rect, in texture points).
  const pl_rect2df& r = params.rect;
  const float rw = std::max(r.x1 - r.x0, 1.0F);
  const float rh = std::max(r.y1 - r.y0, 1.0F);
  const std::string gain_body = std::format(
      "vec2 kirari_uv = (vec2(gl_GlobalInvocationID.xy) + vec2(0.5) - vec2({:.6f}, {:.6f})) / vec2({:.6f}, "
      "{:.6f});\n"
      "float kirari_gain = kirari_dim_at(clamp(kirari_uv, vec2(0.0), vec2(1.0)));\n"
      "color.rgb *= {};\n",
      r.x0, r.y0, rw, rh, curve_ ? "kirari_graded_gain(color.rgb, kirari_gain)" : "kirari_gain");
  pl_custom_shader gain{};
  gain.header = curve_ ? graded_header().c_str() : kGain;
  gain.body = gain_body.c_str();
  gain.description = "flashes: dimming";
  gain.input = PL_SHADER_SIG_COLOR;
  gain.output = PL_SHADER_SIG_COLOR;
  gain.variables = vars.data();
  gain.num_variables = static_cast<int>(curve_ ? vars.size() : vars.size() - 1);  // the points last
  if (!pl_shader_custom(sh, &gain)) {
    pl_dispatch_abort(params.dispatch, &sh);
    ++failed_;
    return failed;
  }
  // 3. Returned to its transfer.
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
