// Sharpening (sharpen.h): sharpen.hook read by libplacebo in its three variants, and the //!PARAM the player
// sets in them (sharpness, sharpen_linear, the points of the grade's curve).
#include "render/sharpen.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "render/shaders.h"

namespace kirari::render {

namespace {

constexpr std::string_view kLinearPass = "//!HOOK LINEAR";
constexpr std::string_view kScaledPass = "//!HOOK SCALED";
constexpr std::string_view kCurveMark = "//@CURVE@\n";

// The //!PARAM of a point of the grade's curve.
std::string point_name(std::size_t point) {
  return std::format("grade_point{}", point);
}

// Parses a variant and sets its sharpen_linear; nothing if the text or its parameters do not read.
std::optional<Sharpen::Variant> parse(pl_gpu gpu, std::string_view text, float linear) {
  const pl_hook* hook = pl_mpv_user_shader_parse(gpu, text.data(), text.size());
  if (hook == nullptr) return std::nullopt;
  pl_var_data* strength = nullptr;
  pl_var_data* linear_param = nullptr;
  Sharpen::Variant out{.hook = hook};
  for (int i = 0; i < hook->num_parameters; ++i) {
    const pl_hook_par& par = hook->parameters[i];
    if (par.type != PL_VAR_FLOAT) continue;
    if (std::string_view(par.name) == "sharpness") strength = par.data;
    if (std::string_view(par.name) == "sharpen_linear") linear_param = par.data;
    for (std::size_t k = 0; k < out.points.size(); ++k)
      if (par.name == point_name(k)) out.points.at(k) = par.data;
  }
  if (strength == nullptr || linear_param == nullptr) {
    pl_mpv_user_shader_destroy(&hook);
    return std::nullopt;
  }
  linear_param->f = linear;
  out.strength = strength;
  return out;
}

}  // namespace

std::string encoded_sharpen(std::string_view hook_text) {
  const std::size_t linear = hook_text.find(kLinearPass);
  const std::size_t scaled = hook_text.find(kScaledPass);
  if (linear == std::string_view::npos || scaled == std::string_view::npos || scaled < linear) return {};
  std::string out(hook_text.substr(0, linear));
  out += "//!HOOK PREOUTPUT";
  out += hook_text.substr(scaled + kScaledPass.size());
  return out;
}

std::string graded_sharpen(std::string_view hook_text) {
  std::string out = encoded_sharpen(hook_text);
  const std::size_t mark = out.find(kCurveMark);
  const std::size_t pass = out.find("//!HOOK");  // a parameter's text runs to the next directive
  if (mark == std::string::npos || pass > mark) return {};
  out.replace(mark, kCurveMark.size(), "#define KIRARI_GRADE_CURVE 1\n" + grade_curve_glsl(point_name));
  std::string points;
  for (std::size_t k = 0; k < GradeCurve::kPoints; ++k)
    points += std::format(
        "//!PARAM {}\n//!DESC PQ code the grade gives source code {:.1f}\n//!TYPE float\n"
        "//!MINIMUM 0.0\n//!MAXIMUM 1.0\n{:.1f}\n\n",
        point_name(k), static_cast<double>(k) * GradeCurve::kStep,
        static_cast<double>(k) / static_cast<double>(GradeCurve::kPoints));
  return out.insert(pass, points);
}

std::expected<Sharpen, Refusal> Sharpen::create(pl_gpu gpu) {
  const std::string_view text = shaders::sharpen;
  const std::string encoded_text = encoded_sharpen(text);
  const std::string graded_text = graded_sharpen(text);
  if (encoded_text.empty() || graded_text.empty())
    return std::unexpected(
        Refusal{RefusalCode::FieldMissing, "sharpen.hook: LINEAR or SCALED pass, or CURVE mark missing"});
  std::optional<Variant> linear = parse(gpu, text, 1.0F);
  std::optional<Variant> encoded = linear ? parse(gpu, encoded_text, 0.0F) : std::nullopt;
  std::optional<Variant> graded = encoded ? parse(gpu, graded_text, 0.0F) : std::nullopt;
  if (graded && std::ranges::find(graded->points, nullptr) == graded->points.end())
    return Sharpen(*linear, *encoded, *graded);
  for (std::optional<Variant>* variant : {&linear, &encoded, &graded})
    if (*variant) pl_mpv_user_shader_destroy(&(*variant)->hook);
  return std::unexpected(Refusal{RefusalCode::VendorCallFailed,
                                 "sharpen.hook unreadable, or //!PARAM sharpness or sharpen_linear missing"});
}

Sharpen::Sharpen(Sharpen&& other) noexcept
    : linear_(std::exchange(other.linear_, {})),
      encoded_(std::exchange(other.encoded_, {})),
      graded_(std::exchange(other.graded_, {})),
      strength_(other.strength_) {}

Sharpen& Sharpen::operator=(Sharpen&& other) noexcept {
  if (this != &other) {
    destroy();
    linear_ = std::exchange(other.linear_, {});
    encoded_ = std::exchange(other.encoded_, {});
    graded_ = std::exchange(other.graded_, {});
    strength_ = other.strength_;
  }
  return *this;
}

Sharpen::~Sharpen() {
  destroy();
}

void Sharpen::destroy() {
  for (Variant* variant : {&linear_, &encoded_, &graded_}) {
    if (variant->hook != nullptr) pl_mpv_user_shader_destroy(&variant->hook);
  }
}

void Sharpen::set_strength(double strength) {
  strength_ = std::isnan(strength) ? 0.0 : std::clamp(strength, 0.0, 1.0);
  for (const Variant& variant : {linear_, encoded_, graded_}) {
    if (variant.strength != nullptr) variant.strength->f = static_cast<float>(strength_);
  }
}

const pl_hook* Sharpen::hook_for_graded(const GradeCurve& curve) {
  if (strength_ <= 0.0) return nullptr;
  for (std::size_t k = 0; k < curve.codes.size(); ++k) graded_.points.at(k)->f = curve.codes.at(k);
  return graded_.hook;
}

}  // namespace kirari::render
