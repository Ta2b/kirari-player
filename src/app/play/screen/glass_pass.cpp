// The passes of the panes of glass (glass_pass.h).
#include "app/play/screen/glass_pass.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

#include <imgui.h>
#include <libplacebo/shaders/colorspace.h>
#include <libplacebo/shaders/custom.h>

#include "app/play/screen/dirty_rects.h"

namespace kirari::app::play {
namespace {

using Four = std::array<float, 4>;

Refusal pass_failed(const char* pass) {
  return Refusal{RefusalCode::VendorCallFailed, pass};
}

pl_shader_desc sampled(const char* name, pl_tex tex) {
  return {
      .desc = {.name = name, .type = PL_DESC_SAMPLED_TEX},
      .binding = {.object = tex, .address_mode = PL_TEX_ADDRESS_CLAMP, .sample_mode = PL_TEX_SAMPLE_LINEAR}};
}

pl_shader_var four(const char* name, const Four& value) {
  return {.var = pl_var_vec4(name), .data = value.data(), .dynamic = true};
}

// The position in the target's pixels, one corner at a time.
struct Corners {
  std::array<std::array<float, 2>, 4> at;
  explicit Corners(const pl_rect2d& r)
      : at{{{static_cast<float>(r.x0), static_cast<float>(r.y0)},
            {static_cast<float>(r.x1), static_cast<float>(r.y0)},
            {static_cast<float>(r.x0), static_cast<float>(r.y1)},
            {static_cast<float>(r.x1), static_cast<float>(r.y1)}}} {}
};

// The region of a level, 2^(level + 1) times smaller than the screen.
pl_rect2d at_level(const pl_rect2d& region, std::size_t level, pl_tex tex) {
  const int divisor = 2 << level;
  return {.x0 = region.x0 / divisor,
          .y0 = region.y0 / divisor,
          .x1 = std::min((region.x1 + divisor - 1) / divisor, tex->params.w),
          .y1 = std::min((region.y1 + divisor - 1) / divisor, tex->params.h)};
}

// --- Shaders ---

// Half the size: a sample between four pixels is their mean.
constexpr const char* kReadPicture = R"(
vec2 glass_uv = glass_at * glass_step.xy;
color = vec4(textureLod(glass_picture, glass_uv, 0.0).rgb, 1.0);
)";
constexpr const char* kReadBoth = R"(
vec2 glass_uv = glass_at * glass_step.xy;
vec4 glass_over = textureLod(glass_under, glass_uv, 0.0);
color = vec4(textureLod(glass_picture, glass_uv, 0.0).rgb * (1.0 - glass_over.a) + glass_over.rgb, 1.0);
)";

// glass_step: from the position to the source's coordinates, then one source pixel times the spacing.
// glass_edge: the region read, a neighbour's old content staying out.
constexpr const char* kDown = R"(
vec2 glass_uv = glass_at * glass_step.xy;
#define GLASS_READ(x, y) \
  textureLod(glass_source, clamp(glass_uv + vec2(x, y) * glass_step.zw, glass_edge.xy, glass_edge.zw), 0.0)
color = (4.0 * GLASS_READ(0.0, 0.0) + GLASS_READ(-1.0, -1.0) + GLASS_READ(1.0, -1.0) +
         GLASS_READ(-1.0, 1.0) + GLASS_READ(1.0, 1.0)) / 8.0;
#undef GLASS_READ
)";
constexpr const char* kUp = R"(
vec2 glass_uv = glass_at * glass_step.xy;
#define GLASS_READ(x, y) \
  textureLod(glass_source, clamp(glass_uv + vec2(x, y) * glass_step.zw, glass_edge.xy, glass_edge.zw), 0.0)
color = (GLASS_READ(-1.0, 0.0) + GLASS_READ(1.0, 0.0) + GLASS_READ(0.0, -1.0) + GLASS_READ(0.0, 1.0) +
         2.0 * (GLASS_READ(-0.5, -0.5) + GLASS_READ(0.5, -0.5) + GLASS_READ(-0.5, 0.5) +
                GLASS_READ(0.5, 0.5))) / 12.0;
#undef GLASS_READ
)";

// Signed distance to the rounded rectangle, negative inside.
constexpr const char* kPaneHeader = R"(
float glass_distance(vec2 p, vec2 half_size, float radius) {
  vec2 q = abs(p) - half_size + radius;
  return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - radius;
}
)";

// The pane's own geometry, shared by the two versions. glass_box: its rectangle; glass_form: radius, width
// of the lens, reach of the shadow, a point in pixels.
constexpr const char* kPaneForm = R"(
vec2 glass_half = 0.5 * (glass_box.zw - glass_box.xy);
vec2 glass_p = glass_at - 0.5 * (glass_box.xy + glass_box.zw);
float glass_d = glass_distance(glass_p, glass_half, glass_form.x);
vec2 glass_q = abs(glass_p) - glass_half + glass_form.x;
vec2 glass_n = glass_q.x > 0.0 && glass_q.y > 0.0 ? normalize(glass_q)
             : glass_q.x > glass_q.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
glass_n *= vec2(glass_p.x < 0.0 ? -1.0 : 1.0, glass_p.y < 0.0 ? -1.0 : 1.0);
float glass_rim = glass_form.y > 0.0 ? 1.0 - clamp(-glass_d / glass_form.y, 0.0, 1.0) : 0.0;
)";

// The light behind, bent. A convex rim whose height follows a squircle, (1 - rim^4)^(1/4), of index 1.5: the
// ray that comes out straight entered closer to the middle, by the tangent of the angle between the normal
// and the refracted ray. The blue bends a little more than the red. The rim is less frosted than the middle,
// which is what lets the bending show.
constexpr const char* kPaneLight = R"(
vec3 glass_c;
if (glass_rim > 0.0) {
  float glass_slope = glass_rim * glass_rim * glass_rim / pow(max(1.0 - pow(glass_rim, 4.0), 1e-3), 0.75);
  float glass_in = atan(glass_slope);
  vec2 glass_bend = -glass_n * glass_form.y * 1.15 * tan(glass_in - asin(sin(glass_in) / 1.5));
  vec2 glass_red = glass_at + glass_bend * 0.95;
  vec2 glass_green = glass_at + glass_bend;
  vec2 glass_blue = glass_at + glass_bend * 1.05;
  vec3 glass_soft = vec3(textureLod(glass_blurred, clamp(glass_red * glass_scale.zw, 0.0, 1.0), 0.0).r,
                         textureLod(glass_blurred, clamp(glass_green * glass_scale.zw, 0.0, 1.0), 0.0).g,
                         textureLod(glass_blurred, clamp(glass_blue * glass_scale.zw, 0.0, 1.0), 0.0).b);
  vec3 glass_clear = vec3(textureLod(glass_sharp, clamp(glass_red * glass_scale.xy, 0.0, 1.0), 0.0).r,
                          textureLod(glass_sharp, clamp(glass_green * glass_scale.xy, 0.0, 1.0), 0.0).g,
                          textureLod(glass_sharp, clamp(glass_blue * glass_scale.xy, 0.0, 1.0), 0.0).b);
  glass_c = mix(glass_soft, glass_clear, 0.55 * smoothstep(0.15, 0.85, glass_rim));
} else {
  glass_c = textureLod(glass_blurred, clamp(glass_at * glass_scale.zw, 0.0, 1.0), 0.0).rgb;
}
if (any(isnan(glass_c)) || any(isinf(glass_c))) glass_c = vec3(0.0);
const vec3 glass_luma = vec3(0.2126, 0.7152, 0.0722);
glass_c = clamp(mix(vec3(dot(glass_c, glass_luma)), glass_c, glass_tone.y), 0.0, 1.0);
float glass_y = dot(pow(glass_c, vec3(2.2)), glass_luma);
float glass_kept = glass_tone.x * (1.0 - exp(-glass_y / glass_tone.x));
glass_c *= glass_tone.x < 1.0 ? pow(glass_kept / max(glass_y, 1e-4), 1.0 / 2.2) : 1.0;
glass_c = mix(glass_c, glass_tint.rgb, glass_tint.a);
glass_c += glass_tone.w * (fract(sin(dot(floor(glass_at), vec2(12.9898, 78.233))) * 43758.5453) - 0.5);
)";
constexpr const char* kPanePlain = R"(
vec3 glass_c = glass_tint.rgb;
)";

// The light comes from the top left; the glass gives a part of it back on the opposite edge. Then the shadow
// around the pane, and the edge smoothed over a pixel.
constexpr const char* kPaneEdge = R"(
float glass_facing = dot(glass_n, normalize(vec2(-0.55, -0.83)));
float glass_line = (glass_d + 0.75 * glass_form.w) / (0.75 * glass_form.w);
float glass_lit = exp(-glass_line * glass_line) *
                  (0.22 + 0.62 * pow(max(glass_facing, 0.0), 1.6) + 0.42 * pow(max(-glass_facing, 0.0), 2.4));
glass_lit += 0.13 * pow(glass_rim, 3.0) * max(glass_facing, 0.0);
glass_c *= 1.0 - 0.16 * glass_rim * glass_rim * clamp(glass_tone.z, 0.0, 1.0);
glass_c += (1.0 - glass_c) * clamp(glass_lit * glass_tone.z, 0.0, 1.0);
float glass_cover = clamp(0.5 - glass_d, 0.0, 1.0);
float glass_dark = 0.0;
if (glass_form.z > 0.0) {
  float reach = glass_distance(glass_p - vec2(0.0, 0.22 * glass_form.z), glass_half, glass_form.x);
  float falling = max(reach / glass_form.z + 0.25, 0.0);
  glass_dark = 0.34 * exp(-3.6 * falling * falling) * (1.0 - smoothstep(0.75, 1.0, reach / glass_form.z));
}
float glass_alpha = glass_cover * glass_solid.x + glass_dark * (1.0 - glass_cover);
color = vec4(glass_c * glass_cover * glass_solid.x / max(glass_alpha, 1e-4), glass_alpha * glass_solid.y);
)";

const std::string& pane_body(bool plain) {
  static const std::string glass = std::string(kPaneForm) + kPaneLight + kPaneEdge;
  static const std::string flat = std::string(kPaneForm) + kPanePlain + kPaneEdge;
  return plain ? flat : glass;
}

}  // namespace

// --- Textures ---

GlassBlur glass_blur(float spread) {
  // One halving spreads over some 1.8 × 2 pixels, each one more doubles it.
  constexpr float kOne = 1.8F;
  const float steps = std::clamp(std::round(std::log2(std::max(spread, 1.0F) / kOne)), 1.0F,
                                 static_cast<float>(kGlassLevels - 1));
  return {.steps = static_cast<std::size_t>(steps),
          .spacing = std::clamp(spread / (kOne * std::exp2(steps)), 0.6F, 1.6F)};
}

GlassPass::~GlassPass() {
  release();
}

void GlassPass::release() {
  for (pl_tex& level : levels_) pl_tex_destroy(gpu_, &level);
}

bool GlassPass::readable(pl_tex picture, const pl_frame& target) {
  return picture != nullptr && picture->params.sampleable && !target.planes[0].flipped &&
         (picture->params.format->caps & PL_FMT_CAP_LINEAR) != 0 &&
         picture->params.w == target.planes[0].texture->params.w &&
         picture->params.h == target.planes[0].texture->params.h;
}

std::expected<void, Refusal> GlassPass::make_levels(pl_tex like) {
  constexpr auto kNeeded = static_cast<pl_fmt_caps>(PL_FMT_CAP_SAMPLEABLE | PL_FMT_CAP_RENDERABLE |
                                                    PL_FMT_CAP_LINEAR | PL_FMT_CAP_BLITTABLE);
  pl_tex_params params{};
  for (const char* name : {"rgba16", "rgba16f", "rgba8"}) {
    const pl_fmt format = pl_find_named_fmt(gpu_, name);
    if (format == nullptr || (format->caps & kNeeded) != kNeeded) continue;
    params.format = format;
    break;
  }
  if (params.format == nullptr)
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "glass: texture format"});
  params.sampleable = true;
  params.renderable = true;
  params.blit_dst = true;
  params.debug_tag = "kirari glass";
  for (std::size_t k = 0; k < levels_.size(); ++k) {
    const int divisor = 2 << k;
    params.w = std::max((like->params.w + divisor - 1) / divisor, 1);
    params.h = std::max((like->params.h + divisor - 1) / divisor, 1);
    const bool fresh = levels_[k] == nullptr || levels_[k]->params.w != params.w ||
                       levels_[k]->params.h != params.h || levels_[k]->params.format != params.format;
    if (!pl_tex_recreate(gpu_, &levels_[k], &params))
      return std::unexpected(pass_failed("pl_tex_recreate (glass)"));
    if (fresh) pl_tex_clear(gpu_, levels_[k], std::array<float, 4>{0.0F, 0.0F, 0.0F, 1.0F}.data());
  }
  return {};
}

// --- Passes ---

namespace {

// One pass: a custom shader over `rect`, its position in glass_at.
struct Pass {
  const char* what;
  const char* header = nullptr;
  const char* body;
  std::span<const pl_shader_desc> textures;
  std::span<const pl_shader_var> values;
};

std::expected<pl_shader, Refusal> begin_pass(pl_gpu gpu, pl_dispatch dispatch, const Pass& pass,
                                             const Corners& corners) {
  const pl_fmt float2 = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 2);
  if (float2 == nullptr)
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "glass: vertex format"});
  pl_shader_va at{};
  at.attr = {.name = "glass_at", .fmt = float2};
  for (std::size_t corner = 0; corner < 4; ++corner) at.data[corner] = corners.at[corner].data();
  pl_custom_shader custom{};
  custom.description = pass.what;
  custom.header = pass.header;
  custom.body = pass.body;
  custom.input = PL_SHADER_SIG_NONE;
  custom.output = PL_SHADER_SIG_COLOR;
  custom.descriptors = pass.textures.data();
  custom.num_descriptors = static_cast<int>(pass.textures.size());
  custom.variables = pass.values.data();
  custom.num_variables = static_cast<int>(pass.values.size());
  custom.vertex_attribs = &at;
  custom.num_vertex_attribs = 1;
  pl_shader sh = pl_dispatch_begin(dispatch);
  if (!pl_shader_custom(sh, &custom)) {
    pl_dispatch_abort(dispatch, &sh);
    return std::unexpected(pass_failed(pass.what));
  }
  return sh;
}

std::expected<void, Refusal> finish_pass(pl_dispatch dispatch, pl_shader sh, pl_tex into,
                                         const pl_rect2d& rect, const pl_blend_params* blend,
                                         const char* what) {
  pl_dispatch_params params{};
  params.shader = &sh;
  params.target = into;
  params.rect = rect;
  params.blend_params = blend;
  if (!pl_dispatch_finish(dispatch, &params)) return std::unexpected(pass_failed(what));
  return {};
}

}  // namespace

std::expected<void, Refusal> GlassPass::read_behind(pl_dispatch dispatch, const Behind& behind,
                                                    const pl_rect2d& region, const pl_frame& target,
                                                    const pl_color_space& ui) const {
  const pl_rect2d rect = at_level(region, 0, levels_[0]);
  const std::array<pl_shader_desc, 2> textures{
      {sampled("glass_picture", behind.picture),
       sampled("glass_under", behind.under != nullptr ? behind.under : behind.picture)}};
  const Four step{2.0F / static_cast<float>(behind.picture->params.w),
                  2.0F / static_cast<float>(behind.picture->params.h), 0.0F, 0.0F};
  const pl_shader_var value = four("glass_step", step);
  const bool both = behind.under != nullptr;
  constexpr const char* kWhat = "glass: the picture behind";
  auto sh = begin_pass(gpu_, dispatch,
                       {.what = kWhat,
                        .body = both ? kReadBoth : kReadPicture,
                        .textures = std::span(textures).first(both ? 2 : 1),
                        .values = std::span(&value, 1)},
                       Corners(rect));
  if (!sh) return std::unexpected(sh.error());
  pl_color_repr repr = target.repr;
  repr.alpha = PL_ALPHA_NONE;
  const pl_color_decode_args decode{.repr = &repr};
  pl_shader_decode_color_ex(*sh, &decode);
  // Highlights above the interface's white are cut: the pane lowers them well below it anyway, and a curve
  // would need its own tables, made again with each scene's metadata.
  pl_color_map_params map = pl_color_map_default_params;
  map.tone_mapping_function = &pl_tone_map_clip;
  map.gamut_mapping = &pl_gamut_map_clip;
  pl_shader_color_map(*sh, &map, target.color, ui, nullptr, false);
  return finish_pass(dispatch, *sh, levels_[0], rect, nullptr, kWhat);
}

std::expected<void, Refusal> GlassPass::blur_step(pl_dispatch dispatch, std::size_t from, std::size_t to,
                                                  const pl_rect2d& region, float spacing) const {
  const pl_tex source = levels_[from];
  const pl_rect2d rect = at_level(region, to, levels_[to]);
  const pl_rect2d read = at_level(region, from, source);
  const auto w = static_cast<float>(source->params.w);
  const auto h = static_cast<float>(source->params.h);
  const float ratio = to > from ? 2.0F : 0.5F;
  const Four step{ratio / w, ratio / h, spacing / w, spacing / h};
  const Four edge{(static_cast<float>(read.x0) + 0.5F) / w, (static_cast<float>(read.y0) + 0.5F) / h,
                  (static_cast<float>(read.x1) - 0.5F) / w, (static_cast<float>(read.y1) - 0.5F) / h};
  const std::array<pl_shader_var, 2> values{four("glass_step", step), four("glass_edge", edge)};
  const pl_shader_desc texture = sampled("glass_source", source);
  constexpr const char* kWhat = "glass: blur";
  auto sh = begin_pass(
      gpu_, dispatch,
      {.what = kWhat, .body = to > from ? kDown : kUp, .textures = std::span(&texture, 1), .values = values},
      Corners(rect));
  if (!sh) return std::unexpected(sh.error());
  return finish_pass(dispatch, *sh, levels_[to], rect, nullptr, kWhat);
}

std::expected<pl_rect2d, Refusal> GlassPass::draw_pane(pl_dispatch dispatch, const GlassShape& shape,
                                                       pl_tex into, const pl_frame& target,
                                                       const pl_color_space& ui, bool plain) const {
  const float around = shape.shadow * 1.25F + 1.0F;
  const pl_rect2d rect{
      .x0 = std::clamp(static_cast<int>(std::floor(shape.min.x - around)), 0, into->params.w),
      .y0 = std::clamp(static_cast<int>(std::floor(shape.min.y - around)), 0, into->params.h),
      .x1 = std::clamp(static_cast<int>(std::ceil(shape.max.x + around)), 0, into->params.w),
      .y1 = std::clamp(static_cast<int>(std::ceil(shape.max.y + around)), 0, into->params.h)};
  if (rect.x1 <= rect.x0 || rect.y1 <= rect.y0) return pl_rect2d{};
  const float least = 0.5F * std::min(shape.max.x - shape.min.x, shape.max.y - shape.min.y);
  const Four box{shape.min.x, shape.min.y, shape.max.x, shape.max.y};
  const Four form{std::min(shape.round, least), std::min(shape.lens, least), shape.shadow, shape.unit};
  const ImVec4& over = plain ? shape.plain : shape.tint;
  const Four tint{over.x, over.y, over.z, over.w};
  const Four tone{shape.brightest, shape.saturation, shape.rim, shape.grain};
  const Four solid{plain ? shape.plain.w : 1.0F, shape.opacity, 0.0F, 0.0F};
  Four scale{};
  std::array<pl_shader_desc, 2> textures{};
  if (!plain) {
    const auto inverse = [](pl_tex tex, float divisor) {
      return std::array<float, 2>{1.0F / (divisor * static_cast<float>(tex->params.w)),
                                  1.0F / (divisor * static_cast<float>(tex->params.h))};
    };
    const auto half = inverse(levels_[0], 2.0F);
    const auto quarter = inverse(levels_[1], 4.0F);
    scale = {half[0], half[1], quarter[0], quarter[1]};
    textures = {sampled("glass_sharp", levels_[0]), sampled("glass_blurred", levels_[1])};
  }
  const std::array<pl_shader_var, 6> values{four("glass_box", box),     four("glass_form", form),
                                            four("glass_tint", tint),   four("glass_tone", tone),
                                            four("glass_solid", solid), four("glass_scale", scale)};
  constexpr const char* kWhat = "glass: pane";
  auto sh = begin_pass(gpu_, dispatch,
                       {.what = kWhat,
                        .header = kPaneHeader,
                        .body = pane_body(plain).c_str(),
                        .textures = std::span(textures).first(plain ? 0 : 2),
                        .values = std::span(values).first(plain ? 5 : 6)},
                       Corners(rect));
  if (!sh) return std::unexpected(sh.error());
  pl_shader_color_map(*sh, nullptr, ui, target.color, nullptr, false);
  pl_color_repr repr = target.repr;
  repr.alpha = PL_ALPHA_INDEPENDENT;  // as the interface: pl_alpha_overlay wants a straight alpha
  pl_shader_encode_color(*sh, &repr);
  if (auto done = finish_pass(dispatch, *sh, into, rect, &pl_alpha_overlay, kWhat); !done)
    return std::unexpected(done.error());
  return rect;
}

std::expected<pl_rect2d, Refusal> GlassPass::draw_plain(pl_dispatch dispatch, const GlassShape& shape,
                                                        pl_tex into, const pl_frame& target,
                                                        const pl_color_space& ui) const {
  return draw_pane(dispatch, shape, into, target, ui, true);
}

std::expected<void, Refusal> GlassPass::draw(pl_dispatch dispatch, std::span<const GlassShape> shapes,
                                             const Behind& behind, const pl_frame& target,
                                             const pl_color_space& ui) {
  if (shapes.empty()) return {};
  const pl_tex into = target.planes[0].texture;
  if (auto made = make_levels(into); !made) return made;
  // The panes side by side share their blur; those apart have each their own region.
  std::vector<pl_rect2d> regions;
  float spread = 0.0F;
  for (const GlassShape& shape : shapes) {
    spread = std::max(spread, shape.blur);
    const float around = 2.5F * shape.blur + 2.0F;
    add_dirty_rect(regions,
                   {std::clamp(static_cast<int>(shape.min.x - around), 0, into->params.w),
                    std::clamp(static_cast<int>(shape.min.y - around), 0, into->params.h),
                    std::clamp(static_cast<int>(std::ceil(shape.max.x + around)), 0, into->params.w),
                    std::clamp(static_cast<int>(std::ceil(shape.max.y + around)), 0, into->params.h)});
  }
  const GlassBlur blur = glass_blur(spread);
  for (const pl_rect2d& region : regions) {
    if (auto done = read_behind(dispatch, behind, region, target, ui); !done) return done;
    for (std::size_t k = 0; k < blur.steps; ++k)
      if (auto done = blur_step(dispatch, k, k + 1, region, blur.spacing); !done) return done;
    for (std::size_t k = blur.steps; k > 1; --k)
      if (auto done = blur_step(dispatch, k, k - 1, region, blur.spacing); !done) return done;
  }
  for (const GlassShape& shape : shapes)
    if (auto done = draw_pane(dispatch, shape, into, target, ui, false); !done)
      return std::unexpected(done.error());
  return {};
}

}  // namespace kirari::app::play
