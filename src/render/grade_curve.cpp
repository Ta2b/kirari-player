// The table of the grade on grays and its GLSL (grade_curve.h).
#include "render/grade_curve.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace kirari::render {
namespace {

// The gamma sharpening measures an SDR source in (sharpen.hook).
constexpr double kSourceGamma = 2.2;
// The least rise from one point to the next: a flat part of the grade (black under the toe, highlights at the
// peak) can still be read back.
constexpr double kLeastRise = 1e-4;

}  // namespace

GradeCurve grade_curve(const GradeParams& params, std::span<const CubeLut* const> luts,
                       const std::optional<OutputTune>& tune) {
  GradeCurve curve;
  double before = 0.0;
  for (std::size_t i = 0; i + 1 < GradeCurve::kPoints; ++i) {
    const double source = std::pow(static_cast<double>(i) * GradeCurve::kStep, kSourceGamma);
    double code = pq::from_nits(grade_neutral(params, luts, tune, source * grade_limits::kSdrWhiteNits));
    if (i == 0) code = 0.0;
    if (i > 0) code = std::max(code, before + kLeastRise);
    curve.codes.at(i) = static_cast<float>(code);
    before = code;
  }
  curve.codes.back() = 1.0F;
  return curve;
}

double graded_nits(const GradeCurve& curve, double nits) {
  const double at = std::pow(std::max(nits, 0.0) / grade_limits::kSdrWhiteNits, 1.0 / kSourceGamma);
  const double x = std::min(at / GradeCurve::kStep, static_cast<double>(GradeCurve::kPoints) - 1.0);
  const std::size_t i = std::min(static_cast<std::size_t>(x), GradeCurve::kPoints - 2);
  return pq::to_nits(std::lerp(static_cast<double>(curve.codes.at(i)),
                               static_cast<double>(curve.codes.at(i + 1)), x - static_cast<double>(i)));
}

// Sums of clamped segments: no search nor indexing in the shader, and each function undoes the other whatever
// the points.
std::string grade_curve_glsl(const std::function<std::string(std::size_t)>& point) {
  std::string source;
  std::string graded;
  for (std::size_t i = 0; i + 1 < GradeCurve::kPoints; ++i) {
    const std::string from = point(i);
    const std::string rise = std::format("({} - {})", point(i + 1), from);
    source += std::format("  x += clamp((graded - {}) / {}, 0.0, 1.0);\n", from, rise);
    graded += std::format("  e += {} * clamp(x - {}.0, 0.0, 1.0);\n", rise, i);
  }
  return std::format(
      "vec3 kirari_source(vec3 graded) {{\n  vec3 x = vec3(0.0);\n{}  return x * {:.1f};\n}}\n"
      "vec3 kirari_graded(vec3 source) {{\n  vec3 x = source / {:.1f};\n  vec3 e = vec3(0.0);\n{}"
      "  return e;\n}}\n",
      source, GradeCurve::kStep, GradeCurve::kStep, graded);
}

}  // namespace kirari::render
