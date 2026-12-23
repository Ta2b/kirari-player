// The two sides of the filter that enlarges a graded frame (graded_scale.h).
#include "render/graded_scale.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>

#include <libplacebo/shaders/colorspace.h>

#include "render/output_tune.h"

namespace kirari::render {
namespace {

// The point of the curve at the source's white.
constexpr std::size_t kWhitePoint = 10;
static_assert(kWhitePoint * GradeCurve::kStep == 1.0);

// Any value of its own: libplacebo sets a failed hook aside by it, for both of its stages.
constexpr std::uint64_t kSignature = 0x6B69726172697363U;

// kirari_to_scale, from PQ codes to what the filter reads, and its inverse kirari_from_scale. Up to the
// source's white, the source's light under the sigmoid of pl_shader_sigmoidize; above it, 1 and the graded
// light in excess, in proportion to the white's.
std::string scale_glsl() {
  const double slope = pl_sigmoid_default_params.slope;
  const double center = pl_sigmoid_default_params.center;
  const double offset = 1.0 / (1.0 + std::exp(slope * center));
  const double scale = 1.0 / (1.0 + std::exp(slope * (center - 1.0))) - offset;
  return grade_curve_glsl([](std::size_t point) { return std::format("kirari_point[{}]", point); }) +
         std::format(R"(
vec3 kirari_to_scale(vec3 code) {{
  vec3 s = pow(min(kirari_source(code), vec3(1.0)), vec3(2.2)) * {1:.9f} + {0:.9f};
  vec3 p = pow(clamp(code, 0.0, 1.0), vec3(1.0 / 78.84375));
  vec3 nits = 10000.0 * pow(max(p - 0.8359375, vec3(0.0)) / (18.8515625 - 18.6875 * p), vec3(6.27739463));
  return {2:.3f} - log(1.0 / s - 1.0) / {3:.3f} + max(nits / kirari_white - 1.0, vec3(0.0));
}}
vec3 kirari_from_scale(vec3 y) {{
  vec3 light = (1.0 / (1.0 + exp({3:.3f} * ({2:.3f} - min(y, vec3(1.0))))) - {0:.9f}) / {1:.9f};
  vec3 code = kirari_graded(pow(clamp(light, 0.0, 1.0), vec3(1.0 / 2.2)));
  vec3 q = pow(clamp(y * kirari_white / 10000.0, 0.0, 1.0), vec3(0.1593017578125));
  vec3 above = pow((0.8359375 + 18.8515625 * q) / (1.0 + 18.6875 * q), vec3(78.84375));
  return mix(code, above, greaterThan(y, vec3(1.0)));
}}
)",
                     offset, scale, center, slope);
}

}  // namespace

bool enlarged(const pl_rect2df& image, const pl_rect2df& target) {
  // The whole points libplacebo renders the target on.
  const float width = std::round(target.x1) - std::round(target.x0);
  const float height = std::round(target.y1) - std::round(target.y0);
  const float from_width = image.x1 - image.x0;
  const float from_height = image.y1 - image.y0;
  return width >= from_width && height >= from_height && (width > from_width || height > from_height);
}

const pl_hook* GradedScaleHook::hook_for(const GradeCurve& curve) {
  curve_ = curve;
  white_nits_ = static_cast<float>(pq::to_nits(static_cast<double>(curve.codes.at(kWhitePoint))));
  hook_.stages = static_cast<pl_hook_stage>(PL_HOOK_PRE_KERNEL | PL_HOOK_POST_KERNEL);
  hook_.input = PL_HOOK_SIG_COLOR;
  hook_.priv = this;
  hook_.hook = &GradedScaleHook::run;
  hook_.signature = kSignature;
  return &hook_;
}

pl_hook_res GradedScaleHook::run(void* priv, const pl_hook_params* params) {
  return static_cast<const GradedScaleHook*>(priv)->apply(*params);
}

pl_hook_res GradedScaleHook::apply(const pl_hook_params& params) const {
  static const std::string kHeader = scale_glsl();
  const bool before = params.stage == PL_HOOK_PRE_KERNEL;
  pl_var points = pl_var_float("kirari_point");
  points.dim_a = static_cast<int>(GradeCurve::kPoints);
  const std::array<pl_shader_var, 2> vars{
      pl_shader_var{.var = points, .data = curve_.codes.data(), .dynamic = true},
      pl_shader_var{.var = pl_var_float("kirari_white"), .data = &white_nits_, .dynamic = true}};
  pl_custom_shader convert{};
  convert.header = kHeader.c_str();
  convert.body =
      before ? "color.rgb = kirari_to_scale(color.rgb);\n" : "color.rgb = kirari_from_scale(color.rgb);\n";
  convert.description =
      before ? "graded frame: before its enlargement" : "graded frame: after its enlargement";
  convert.input = PL_SHADER_SIG_COLOR;
  convert.output = PL_SHADER_SIG_COLOR;
  convert.variables = vars.data();
  convert.num_variables = static_cast<int>(vars.size());
  if (before) {
    // libplacebo refuses a shader without a size at this stage: the image's own.
    convert.output_w = static_cast<int>(std::lround(std::abs(params.rect.x1 - params.rect.x0)));
    convert.output_h = static_cast<int>(std::lround(std::abs(params.rect.y1 - params.rect.y0)));
  }
  pl_hook_res res{};
  if (!pl_shader_custom(params.sh, &convert)) {
    res.failed = true;
    return res;
  }
  res.output = PL_HOOK_SIG_COLOR;
  res.sh = params.sh;
  res.repr = params.repr;
  res.color = params.color;
  res.components = params.components;
  res.rect = params.rect;
  return res;
}

}  // namespace kirari::render
