// HDR grade decision (grade_params.h): validation of the settings, hook parameter values for a route, a
// source and a display, SDR output of the anime method, true-black thresholds.
#include "render/grade_params.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <string_view>

namespace kirari::render {
namespace {

// A float slider read back as a double exceeds its bound by a hair (0.8f is 0.800000012): the 1e-6 margin
// keeps play.toml files written that way, without widening the range.
std::expected<void, Refusal> check(std::string_view field, double value, core::Range<double> range) {
  const double slack = 1e-6 * std::max(1.0, std::abs(range.hi));
  if (std::isnan(value) || value < range.lo - slack || value > range.hi + slack) {
    return std::unexpected(
        Refusal{RefusalCode::FieldOutOfRange,
                std::format("grade.{} = {} ({} to {})", field, value, range.lo, range.hi)});
  }
  return {};
}

// Response of the grade sliders: the travel (0 to `hi`) does not change, the effect does. A power < 1 lifts
// the low and middle positions (the slider "takes" as soon as it is touched), `gain` > 1 pushes the end stop.
double response(double x, double hi, double gain, double exponent = 0.7) {
  if (!(x > 0.0)) return 0.0;
  return gain * hi * std::pow(std::min(x, hi) / hi, exponent);
}
double shadows_effect(double shadows) {
  return std::min(response(shadows, 0.8, 1.2), 0.95);
}
// The black toe widens with the slider: more dark mid-grays are deepened, not only the very bottom.
double shadow_knee_for(double shadows, double white) {
  return white * (0.25 + 0.30 * std::min(shadows / 0.8, 1.0));
}

// The player's scene, at the grade image's scale: SDR white is sdr_white there.
void apply_scene_light(const GradeSettings& s, GradeParams& p) {
  if (s.series_apl_nits > 0.0) p.fs_series = s.series_apl_nits * p.sdr_white / grade_limits::kSdrWhiteNits;
  if (!s.scene_light) return;
  p.fs_apl = std::max(s.scene_light->apl_nits, 0.0) * p.sdr_white / grade_limits::kSdrWhiteNits;
}

// The punch of the anime pass (100%: the method as is).
void apply_anime(const GradeSettings& s, GradeParams& p) {
  p.an_punch = std::clamp((s.anime_contrast - 100) / 100.0, -1.0, 1.0);  // kAnimePercent: 0 to 200 %
  p.an_chroma = std::clamp(s.anime_saturation / 100.0, 0.0, 2.0);
  // Extended colors, always whole: the HDR grade uses the display's gamut; whoever wants the source's colors
  // turns the grade off.
  p.an_gamut = 1.0;
  p.emit_strength = s.emitters ? 1.0 : 0.0;
  p.emit_view = s.emitters_mask ? 1.0 : 0.0;
}

}  // namespace

std::expected<void, Refusal> check_grade_settings(const GradeSettings& s) {
  using namespace grade_limits;
  const core::Range<double> percent{kAnimePercent.lo, kAnimePercent.hi};
  for (const auto& result :
       {check("shadows", s.shadows, kShadows), check("black_lo", s.black_lo, kBlackNits),
        check("black_hi", s.black_hi, kBlackNits), check("anime_contrast", s.anime_contrast, percent),
        check("anime_saturation", s.anime_saturation, percent)}) {
    if (!result) return result;
  }
  return {};
}

std::expected<GradeDecision, Refusal> decide_grade(const GradeSettings& s, const GradeContext& context) {
  if (auto ok = check_grade_settings(s); !ok) return std::unexpected(ok.error());
  if (auto ok = check("peak", context.peak_nits, grade_limits::kPeakNits); !ok)
    return std::unexpected(ok.error());

  const double peak = context.peak_nits;
  // Paper white (203 nits) stays below the peak.
  const double paper = std::floor(std::min(grade_limits::kSdrWhiteNits, 0.75 * peak) + 0.5);
  // The native route (the default); or SDR mode on an HDR10 output: the SDR image is graded in the PQ
  // container at paper white (limited highlights), instead of staying ungraded.
  const bool native = context.route == core::HdrMode::Native;
  GradeDecision decision;
  // An SDR output takes the PQ grade brought back to SDR (sdr_tonemap); an HDR source is not graded.
  if (!s.grade || !context.enabled || !context.output_pq || context.source_hdr) return decision;
  decision.mode = GradeMode::Native;

  GradeParams& p = decision.params;
  p.peak = peak;
  p.paper = paper;
  p.shadows = shadows_effect(s.shadows);
  p.shadow_knee = shadow_knee_for(s.shadows, paper);
  p.sdr_white = grade_limits::kSdrWhiteNits;
  // The native route puts the source's white at 203 nits; SDR mode on an HDR10 output keeps paper white.
  if (native) {
    p.adapt = 1.0;
    p.paper = 0.5 * peak;
  }
  // Without true black (non-OLED display, or turned off), the pass is skipped.
  p.black_lo = s.true_black ? s.black_lo : 0.0;
  p.black_hi = s.true_black ? s.black_hi : 0.0;
  apply_anime(s, p);
  apply_scene_light(s, p);
  return decision;
}

void sdr_tonemap(GradeParams& p) {
  // Without the LUT stack: tuned to compensate KWin's compression, it carries SDR white toward 5,500 nits,
  // and the curve toward SDR would clip a quarter of the range at white.
  p.look_mixes.fill(0.0);
  p.look_pq = 0.0;
  p.emit_strength = 0.0;
  p.emit_view = 0.0;
  p.sdr_tm = 1.0;
  // True black stays: its thresholds are measured on this output, in nits of the PQ image that the last pass
  // brings back to SDR (PlaceboScreen::grade_ramp). The source's white, the scene's key, the margin above
  // surfaces.
  const double white = p.adapt > 0.5 ? p.sdr_white : p.paper;
  const double key = std::clamp((p.fs_apl >= 0.0 ? p.fs_apl : 0.15 * white) / p.sdr_white, 0.0, 1.0);
  const double t = std::clamp((key - 0.30) / 0.40, 0.0, 1.0);
  p.tm_white = p.sdr_white * p.an_lift;
  p.tm_top = std::max(p.peak * (1.0 - 0.5 * t * t * (3.0 - 2.0 * t)), 1.25 * p.tm_white);
}

void steady_hdr(GradeParams& p) {
  p.fs_apl = -1.0;
}

std::optional<BlackThresholds> black_thresholds(std::span<const double> step_nits, double steps) {
  if (step_nits.size() < 2 || std::isnan(steps)) return std::nullopt;
  steps = std::clamp(steps, grade_limits::kBlackSteps.lo, grade_limits::kBlackSteps.hi);
  const double last = static_cast<double>(step_nits.size() - 1);
  const double at = std::min(steps, last);
  const auto below = static_cast<std::size_t>(std::floor(at));
  const std::size_t above = std::min(below + 1, step_nits.size() - 1);
  const double hi = std::lerp(step_nits[below], step_nits[above], at - static_cast<double>(below));
  const double lo = 0.5 * (step_nits[0] + step_nits[1]);
  // A first step above the thresholds' range (an aberrant ramp, a raised output) would make decide_grade
  // refuse the whole grade: no true black instead.
  if (!(hi > lo) || lo < 0.0 || lo >= grade_limits::kBlackNits.hi) return std::nullopt;
  return BlackThresholds{.lo = lo, .hi = std::min(hi, grade_limits::kBlackNits.hi)};
}

}  // namespace kirari::render
