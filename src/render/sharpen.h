// Sharpening: the embedded mpv hook sharpen.hook (adaptive unsharp mask on SCALED, in encoded values), loaded
// by pl_mpv_user_shader_parse. The app/play compositor passes it to pl_render_image before the grade.
//
// Two variants of the same hook. An SDR source: the hook's LINEAR pass makes libplacebo linearize it, so
// SCALED always receives linear light, which the hook encodes back. An HDR source cannot go that way: in
// libplacebo v7.387 (renderer.c, pass_scale_main) a LINEAR hook linearizes it too as soon as the scaler's FBO
// is floating point (1.0 = 203 nits), which changed its scaling even at a minimal strength, and the hook read
// that linear light as encoded values (no sharpening above 203 nits). For it, the variant without the LINEAR
// pass sharpens on PREOUTPUT instead of SCALED: after color management, in the output's encoded values (PQ or
// gamma), whatever the scaler did, and its scaling stays the one it has without sharpening.
#pragma once

#include <expected>
#include <string>
#include <string_view>

#include <libplacebo/shaders/custom.h>

#include "core/types.h"

namespace kirari::render {

// sharpen.hook without its LINEAR pass, its SCALED pass on PREOUTPUT (the HDR variant); empty if the text
// does not have the expected passes.
std::string encoded_sharpen(std::string_view hook_text);

class Sharpen {
 public:
  // VendorCallFailed: the hook cannot be read; FieldMissing: its //!PARAM sharpness is missing.
  static std::expected<Sharpen, Refusal> create(pl_gpu gpu);

  Sharpen(Sharpen&& other) noexcept;
  Sharpen& operator=(Sharpen&& other) noexcept;
  Sharpen(const Sharpen&) = delete;
  Sharpen& operator=(const Sharpen&) = delete;
  ~Sharpen();

  // The strength, from 0 to 1 (clamped); taken into account at the next render.
  void set_strength(double strength);
  double strength() const { return strength_; }
  // The hook to set for the source of the coming render, nullptr at strength 0: the image is then left
  // untouched. No side effect.
  const pl_hook* hook_for(bool sdr_source) const {
    if (strength_ <= 0.0) return nullptr;
    return sdr_source ? linear_.hook : encoded_.hook;
  }
  const pl_hook* hook() const { return hook_for(true); }

  // A parsed variant and its //!PARAM sharpness.
  struct Variant {
    const pl_hook* hook = nullptr;
    pl_var_data* strength = nullptr;
  };

 private:
  Sharpen(Variant linear, Variant encoded) : linear_(linear), encoded_(encoded) {}
  void destroy();
  Variant linear_;   // SDR source: LINEAR then SCALED, sharpen_linear = 1
  Variant encoded_;  // HDR source: PREOUTPUT alone, sharpen_linear = 0
  double strength_ = 0.0;
};

}  // namespace kirari::render
