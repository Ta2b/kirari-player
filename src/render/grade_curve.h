// The HDR10 grade on a gray, as a table read both ways: from the source's light to the grade's PQ code, and
// back. A frame graded before the warp (chain/run/source_grade.h) reaches the screen in PQ, but the flash
// limiter (flash_dim.h) and sharpening (sharpen.h) are defined on the source: through this curve they read
// its light back and the frame comes out as if they had run before the grade. Applied to the graded light
// instead, the limiter left up to 146 nits of a flash it brings down to 13, and an edge glowed at up to three
// times its flat area.
//
// The curve is that of grays: a color goes through it by its luminance (the limiter, one gain for the three
// channels) or channel by channel (sharpening). It comes out close to the grade, vivid colors apart: the
// grade gives them more light than the grays of their luminance (graded_frame_gpu_test.cpp, on the shipped
// LUTs).
#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <string>

#include "render/cube_lut.h"
#include "render/grade_params.h"
#include "render/output_tune.h"

namespace kirari::render {

struct GradeCurve {
  // The source codes of the points: gamma 2.2, 1 at the source's white. The last but one, 1.3, is above what
  // sharpening adds to a white (a quarter of the difference).
  static constexpr double kStep = 0.1;
  static constexpr std::size_t kPoints = 15;
  // The PQ code the grade gives each point, strictly increasing. The last one is the end of PQ: what the
  // grade puts above the source's range (emitters, wide colors) stays in the last segment and comes back
  // unchanged.
  std::array<float, kPoints> codes{};
  friend bool operator==(const GradeCurve&, const GradeCurve&) = default;
};

// The curve of an HDR10 grade, with the LUTs of its stack and its compression (nothing: skipped).
GradeCurve grade_curve(const GradeParams& params, std::span<const CubeLut* const> luts,
                       const std::optional<OutputTune>& tune);

// What the grade makes of a gray of `nits` in the source (its white at 203), read on its curve: nits of the
// PQ signal.
double graded_nits(const GradeCurve& curve, double nits);

// GLSL: vec3 kirari_source(vec3 graded), the source codes of PQ codes, and its inverse vec3
// kirari_graded(vec3 source). `point` names the shader's variable that holds a point of GradeCurve::codes.
std::string grade_curve_glsl(const std::function<std::string(std::size_t)>& point);

}  // namespace kirari::render
