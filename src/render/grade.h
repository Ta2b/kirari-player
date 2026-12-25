// Grade: the HDR grade of an output, its settings and its LUTs. The renderer runs it as hooks at the OUTPUT
// stage (hooks); a source image can go straight through it, without a renderer (draw). Internal to render.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>

#include <libplacebo/dispatch.h>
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
  // VendorCallFailed: the GPU cannot run the pass, or a hook cannot be read.
  static std::expected<Grade, Refusal> create(pl_gpu gpu, Target target = Target::Display);

  Grade(Grade&&) noexcept;
  Grade& operator=(Grade&&) noexcept;
  Grade(const Grade&) = delete;
  Grade& operator=(const Grade&) = delete;
  ~Grade();

  // Taken into account at the next render.
  void set_params(const GradeParams& params);
  const GradeParams& params() const;
  // --hdr-metadata: the compression toward the display, done by the grade, for KDE's SDR brightness
  // `reference` and the display's peak `peak` (displayed nits); nullopt: skipped (render/output_tune.h).
  struct KwinMatch {
    double reference = 200.0;
    double peak = 1000.0;
    friend bool operator==(const KwinMatch&, const KwinMatch&) = default;
  };
  void set_kwin_match(std::optional<KwinMatch> match);
  // What the compression returns (top of its curve, surface white), in displayed nits; nothing when it is
  // skipped.
  std::optional<OutputTune> output() const;
  // The curve of the HDR10 grade set, for a frame that already carries it (grade_curve.h); nothing for an SDR
  // output, whose grade is close to the identity.
  const std::optional<GradeCurve>& curve() const;

  // The look: up to kLookSlots 3D LUTs chained, each read as is and blended at its strength
  // (GradeParams::look_mixes). nullptr: slot skipped. Two slots with the same content share their texture.
  // Only call it when a LUT changes; strengths go through set_params. Refusal if a texture cannot be made:
  // the old LUTs stay.
  std::expected<void, Refusal> set_looks(const std::array<const CubeLut*, kLookSlots>& luts);
  // The same, shared without a copy (the true-black ramp reuses the display's stack).
  std::expected<void, Refusal> set_looks(const std::array<std::shared_ptr<const CubeLut>, kLookSlots>& luts);
  // The LUTs set, in slot order (nullptr: none), shared: a slot that repeats a LUT holds the same object as
  // the first. Whoever keeps them compares them by identity, without a copy.
  std::array<std::shared_ptr<const CubeLut>, kLookSlots> shared_looks() const;
  // At least one LUT applies: an SDR output cuts the whole stack (sdr_tonemap).
  bool look_active() const;

  // In execution order: the emitter detector when it is on, then the grade.
  std::span<const pl_hook* const> hooks() const;
  // A source image straight to its graded codes (grade_pass.h): `out`, of the same size, must be storable.
  // Where takes() is false, pl_render_image and the hooks do the same with the conversions it lacks.
  bool takes(const pl_color_space& source, const pl_color_space& target);
  bool draw(pl_dispatch dispatch, pl_tex in, pl_tex out);

  // The fills of the look's table since the creation (tests).
  std::uint64_t table_fills() const;
  // The GPU refused the last grade while rendering: images come out without it.
  bool failed() const;

 private:
  struct Impl;
  explicit Grade(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace kirari::render
