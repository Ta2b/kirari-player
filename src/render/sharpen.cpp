// Sharpening (sharpen.h): sharpen.hook read by libplacebo in its two variants, and the two //!PARAM the
// player sets in them (sharpness, sharpen_linear).
#include "render/sharpen.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "render/shaders.h"

namespace kirari::render {

namespace {

constexpr std::string_view kLinearPass = "//!HOOK LINEAR";
constexpr std::string_view kScaledPass = "//!HOOK SCALED";

// Parses a variant and sets its sharpen_linear; nothing if the text or its parameters do not read.
std::optional<Sharpen::Variant> parse(pl_gpu gpu, std::string_view text, float linear) {
  const pl_hook* hook = pl_mpv_user_shader_parse(gpu, text.data(), text.size());
  if (hook == nullptr) return std::nullopt;
  pl_var_data* strength = nullptr;
  pl_var_data* linear_param = nullptr;
  for (int i = 0; i < hook->num_parameters; ++i) {
    const pl_hook_par& par = hook->parameters[i];
    if (par.type != PL_VAR_FLOAT) continue;
    if (std::string_view(par.name) == "sharpness") strength = par.data;
    if (std::string_view(par.name) == "sharpen_linear") linear_param = par.data;
  }
  if (strength == nullptr || linear_param == nullptr) {
    pl_mpv_user_shader_destroy(&hook);
    return std::nullopt;
  }
  linear_param->f = linear;
  return Sharpen::Variant{.hook = hook, .strength = strength};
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

std::expected<Sharpen, Refusal> Sharpen::create(pl_gpu gpu) {
  const std::string_view text = shaders::sharpen;
  const std::string encoded_text = encoded_sharpen(text);
  if (encoded_text.empty())
    return std::unexpected(Refusal{RefusalCode::FieldMissing, "sharpen.hook: LINEAR or SCALED pass missing"});
  std::optional<Variant> linear = parse(gpu, text, 1.0F);
  std::optional<Variant> encoded = linear ? parse(gpu, encoded_text, 0.0F) : std::nullopt;
  if (linear && encoded) return Sharpen(*linear, *encoded);
  if (linear) pl_mpv_user_shader_destroy(&linear->hook);
  return std::unexpected(Refusal{RefusalCode::VendorCallFailed,
                                 "sharpen.hook unreadable, or //!PARAM sharpness or sharpen_linear missing"});
}

Sharpen::Sharpen(Sharpen&& other) noexcept
    : linear_(std::exchange(other.linear_, {})),
      encoded_(std::exchange(other.encoded_, {})),
      strength_(other.strength_) {}

Sharpen& Sharpen::operator=(Sharpen&& other) noexcept {
  if (this != &other) {
    destroy();
    linear_ = std::exchange(other.linear_, {});
    encoded_ = std::exchange(other.encoded_, {});
    strength_ = other.strength_;
  }
  return *this;
}

Sharpen::~Sharpen() {
  destroy();
}

void Sharpen::destroy() {
  for (Variant* variant : {&linear_, &encoded_}) {
    if (variant->hook != nullptr) pl_mpv_user_shader_destroy(&variant->hook);
  }
}

void Sharpen::set_strength(double strength) {
  strength_ = std::isnan(strength) ? 0.0 : std::clamp(strength, 0.0, 1.0);
  for (const Variant& variant : {linear_, encoded_}) {
    if (variant.strength != nullptr) variant.strength->f = static_cast<float>(strength_);
  }
}

}  // namespace kirari::render
