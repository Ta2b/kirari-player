// Grade: the grade's mpv hooks loaded by pl_mpv_user_shader_parse, and their parameters. Internal to render:
// the compositor passes them to pl_render_image at the OUTPUT stage.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>

#include <libplacebo/shaders/custom.h>

#include "core/types.h"
#include "render/cube_lut.h"
#include "render/grade_curve.h"
#include "render/grade_params.h"
#include "render/output_tune.h"

namespace kirari::render {

class Grade {
 public:
  // The video output calls the grade before the YCbCr components are encoded, while the display keeps OUTPUT.
  enum class Target { Display, Yuv };
  // VendorCallFailed: a hook cannot be read; FieldMissing: an expected //!PARAM is missing.
  static std::expected<Grade, Refusal> create(pl_gpu gpu, Target target = Target::Display);

  Grade(Grade&&) noexcept;
  Grade& operator=(Grade&&) noexcept;
  Grade(const Grade&) = delete;
  Grade& operator=(const Grade&) = delete;
  ~Grade();

  // Writes each value into the //!PARAM of the same name; taken into account at the next render.
  void set_params(const GradeParams& params);
  const GradeParams& params() const;
  // --hdr-metadata: the compression toward the display, done by the grade (last pass), for KDE's SDR
  // brightness `reference` and the display's peak `peak` (displayed nits); nullopt: pass skipped
  // (render/output_tune.h).
  struct KwinMatch {
    double reference = 200.0;
    double peak = 1000.0;
    friend bool operator==(const KwinMatch&, const KwinMatch&) = default;
  };
  void set_kwin_match(std::optional<KwinMatch> match);
  // What the last pass returns (top of its curve, surface white), in displayed nits; nothing when it is
  // skipped.
  std::optional<OutputTune> output() const;
  // The curve of the HDR10 grade set, for a frame that already carries it (grade_curve.h); nothing for an SDR
  // output, whose grade is close to the identity.
  const std::optional<GradeCurve>& curve() const;

  // The look: up to kLookSlots 3D LUTs chained in the shader of anime-hdr-look.hook, each read as is and
  // blended at its strength (the player's single table, look_table.h, is 129 points per side).
  // nullptr: slot skipped. Two slots with the same content share their texture. Remakes the look hook, so
  // only call it when a LUT changes; strengths go through set_params, without remaking anything. Refusal if
  // libplacebo cannot read a texture: the old hook stays.
  std::expected<void, Refusal> set_looks(const std::array<const CubeLut*, kLookSlots>& luts);
  // The same, shared without a copy (the true-black ramp reuses the display's stack).
  std::expected<void, Refusal> set_looks(const std::array<std::shared_ptr<const CubeLut>, kLookSlots>& luts);
  // The LUTs set, in slot order (nullptr: none), shared: a slot that repeats a LUT holds the same object as
  // the first. Whoever keeps them compares them by identity, without a copy.
  std::array<std::shared_ptr<const CubeLut>, kLookSlots> shared_looks() const;

  // At least one LUT applies: an SDR output cuts the whole stack (sdr_tonemap).
  bool look_active() const;
  // The single-table look (GradeParams::look_table, render/look_table.h): true when hooks() puts it in place
  // of the exact hook; false without a request, or if the GPU refused it, at creation or while rendering (the
  // exact hook then stays).
  bool look_table_active() const;
  // The table builds since its creation (tests).
  std::uint64_t look_table_builds() const;

  // In execution order: the grade, the look, then the true black.
  std::span<const pl_hook* const> hooks() const;
  // The value set for a //!PARAM of the grade or of its last pass (after set_params, set_kwin_match), nullopt
  // if it is not there.
  std::optional<float> param(std::string_view name) const;

 private:
  struct Impl;
  explicit Grade(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace kirari::render
