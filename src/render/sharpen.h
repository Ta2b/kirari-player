// Sharpening: the embedded mpv hook sharpen.hook (adaptive unsharp mask on SCALED, in encoded values), loaded
// by pl_mpv_user_shader_parse. The app/play compositor passes it to pl_render_image before the grade.
#pragma once

#include <expected>

#include <libplacebo/shaders/custom.h>

#include "core/types.h"

namespace kirari::render {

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
  // The hook to set, nullptr at strength 0: the image is then left untouched. No side effect.
  const pl_hook* hook() const { return strength_ > 0.0 ? hook_ : nullptr; }
  // The same, set for the source of the coming render: SDR, libplacebo linearizes it for its filter and the
  // hook receives it in linear light; an HDR source stays encoded. Writes the //!PARAM sharpen_linear, which
  // the hook shares: not const, called once per composition.
  const pl_hook* hook_for(bool sdr_source) {
    if (linear_ != nullptr) linear_->f = sdr_source ? 1.0F : 0.0F;
    return hook();
  }

 private:
  Sharpen(const pl_hook* hook, pl_var_data* param, pl_var_data* linear)
      : hook_(hook), param_(param), linear_(linear) {}
  const pl_hook* hook_ = nullptr;
  pl_var_data* param_ = nullptr;
  pl_var_data* linear_ = nullptr;  // //!PARAM sharpen_linear
  double strength_ = 0.0;
};

}  // namespace kirari::render
