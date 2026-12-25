// Dimming of dangerous flashes at display time (flash_dim.h): the image read, linearized, multiplied by its
// gain (for a graded frame, the one its grade makes of it), then returned to its transfer.
#include "render/flash_dim.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <format>
#include <string>

#include <libplacebo/dispatch.h>
#include <libplacebo/shaders/colorspace.h>

#include "core/fnv1a.h"

namespace kirari::render {
namespace {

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
      grade_curve_glsl([](std::size_t point) { return std::format("kirari_point[{}]", point); }) +
      kGradedGain;
  return text;
}

std::uint64_t hash_of(float gain, const std::optional<GradeCurve>& curve) {
  std::uint64_t hash = core::fnv1a_step(core::kFnv1aBasis, std::bit_cast<std::uint32_t>(gain));
  if (curve)
    for (const float code : curve->codes) hash = core::fnv1a_step(hash, std::bit_cast<std::uint32_t>(code));
  return hash;
}

}  // namespace

float graded_flash_gain(float gain, const GradeCurve& curve, const FlashStep& step) {
  // The tallest step on screen, from black to the lightest dark frame, once the light is multiplied by
  // `share`.
  const auto shown = [&](double share) {
    constexpr int kSteps = 8;
    double most = 0.0;
    for (int i = 0; i <= kSteps; ++i) {
      const double low = step.darkest * i / kSteps;
      most =
          std::max(most, graded_nits(curve, (low + step.source) * share) - graded_nits(curve, low * share));
    }
    return most;
  };
  double share = 1.0;
  if (shown(share) > step.shown) {
    double lo = 0.0;
    for (int i = 0; i < 16; ++i) {
      const double middle = 0.5 * (lo + share);
      (shown(middle) > step.shown ? share : lo) = middle;
    }
  }
  const double dimmed = std::clamp((1.0 - static_cast<double>(gain)) / (1.0 - 2.0 * step.floor), 0.0, 1.0);
  return static_cast<float>(static_cast<double>(gain) * std::lerp(1.0, share, dimmed));
}

const pl_hook* FlashDimHook::hook_for(float gain, const std::optional<GradeCurve>& graded) {
  if (gain >= 0.999F) return nullptr;
  gain_ = std::max(gain, 0.0F);
  curve_ = graded;
  hook_.stages = PL_HOOK_RGB;
  hook_.input = PL_HOOK_SIG_TEX;
  hook_.priv = this;
  hook_.hook = &FlashDimHook::run;
  // The signature follows the gain: an image kept by libplacebo (frame mixing) does not reuse a render with
  // another one.
  hook_.signature = hash_of(gain_, curve_);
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
  // 2. In linear light, the gain.
  pl_shader_linearize(sh, &params.color);
  pl_var points = pl_var_float("kirari_point");
  points.dim_a = static_cast<int>(GradeCurve::kPoints);
  const std::array vars{
      pl_shader_var{.var = pl_var_float("kirari_gain"), .data = &gain_, .dynamic = true},
      pl_shader_var{.var = points, .data = curve_ ? curve_->codes.data() : nullptr, .dynamic = true}};
  pl_custom_shader gain{};
  gain.header = curve_ ? graded_header().c_str() : nullptr;
  gain.body =
      curve_ ? "color.rgb *= kirari_graded_gain(color.rgb, kirari_gain);\n" : "color.rgb *= kirari_gain;\n";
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
