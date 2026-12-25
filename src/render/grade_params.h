// Settings and parameters of the HDR grade, without a GPU.
//
// GradeSettings holds the grade settings (play.toml, grade section); decide_grade() derives from them, for a
// given route, source and display, the grade mode and the values the grade's pass reads (grade_pass.h).
// tests/unit/render/grade_params_test.cpp pins its outputs.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string_view>

#include "core/profile.h"
#include "core/types.h"
#include "render/cube_lut.h"

namespace kirari::render {

// --- Setting ranges ---

// Inclusive ranges: an out-of-range value is refused, never corrected.
namespace grade_limits {
inline constexpr core::Range<double> kShadows{0.0, 0.8};
inline constexpr core::Range<double> kBlackNits{0.0, 50.0};
inline constexpr core::Range<double> kPeakNits{100.0, 10000.0};
// OLED true black: end of the toe, in source code steps above black.
inline constexpr core::Range<double> kBlackSteps{0.5, 8.0};
// Saturation and contrast of the anime method, in %: the menu, play.toml and the grade read the same range.
inline constexpr core::Range<int> kAnimePercent{0, 200};
// Grade peak when the display does not say.
inline constexpr double kDefaultPeakNits = 1000.0;
// The white of an SDR source on the native route: 203 nits (BT.2408).
inline constexpr double kSdrWhiteNits = 203.0;
}  // namespace grade_limits

// --- Settings ---

// The surface lift (GradeParams::an_lift), the same for all shots: a per-shot exposure would make the same
// set jump from one shot to the next in HDR, and tm_white would cancel it in SDR. Only the SDR output's
// margin follows the shot (fs_apl, tm_top).
inline constexpr double kAnimeLift = 1.15;

// The scene light the player knows (analysis at ingestion, shot pre-analysis): its average luminance at the
// 203 cd/m² SDR white and its share of large bright flat areas. The grade's SDR output derives from it the
// margin above surfaces (GradeParams::fs_apl, tm_top): the peak in a dark scene, less in a bright scene.
struct SceneLight {
  double apl_nits = 0.0;
  double lit = 0.0;
  friend bool operator==(const SceneLight&, const SceneLight&) = default;
};

// An HDR source is not graded; the native route puts the source's white at 203 nits; SDR mode on an HDR10
// output puts it at a fixed paper white of 203 nits, clamped to 75% of the peak.
struct GradeSettings {
  bool grade = true;      // grade on
  double shadows = 0.50;  // the maximum of the dynamic deep blacks
  // The scene light of the coming frame; empty, unknown. Never written into play.toml.
  std::optional<SceneLight> scene_light;
  // The median of the known shots' average luminances (nits at the 203 white; 0: unknown), for deep blacks.
  // Never written into play.toml.
  double series_apl_nits = 0.0;
  // The punch of the "anime HDR" method (--anime-contrast, --anime-saturation), in %; 100: the method as is.
  // Written into play.toml by the menu (settings_toml.cpp); an option given by hand is not
  // (settings_to_save).
  int anime_contrast = 100;
  int anime_saturation = 100;
  // Highlight/light detector in the top third ([hdr] bright_lights): experimental, off by default (skin and
  // whites taken for lights).
  bool emitters = false;
  bool emitters_mask = false;  // heat-map view of the mask (--emitters-mask; never written into play.toml)
  double black_lo = 0.0;       // nits: OLED true black below this threshold
  double black_hi = 0.0;       // nits: end of the toe; <= black_lo, the pass is skipped
  bool true_black = false;     // true black: black_lo / black_hi pass (OLED, or forced)
  friend bool operator==(const GradeSettings&, const GradeSettings&) = default;
};

// FieldOutOfRange naming the field ("grade.shadows").
std::expected<void, Refusal> check_grade_settings(const GradeSettings& settings);

// --- Values of the pass ---

// What is graded, and how. An SDR output takes the PQ grade brought back to SDR (sdr_tonemap).
enum class GradeMode : std::uint8_t {
  Neutral,  // no grade: non-PQ output, grade off, or HDR source
  Native,   // SDR converted by libplacebo to PQ (native route, or SDR mode on an HDR10 output)
};

struct GradeContext {
  core::HdrMode route = core::HdrMode::Off;  // the HDR route played
  bool source_hdr = false;                   // PQ or HLG source
  bool output_pq = false;                    // the target is encoded in PQ; otherwise SDR BT.709
  bool enabled = true;                       // the user's A/B toggle
  double peak_nits = grade_limits::kDefaultPeakNits;
};

// The grade's values, in nits unless said otherwise.
struct GradeParams {
  double peak = 1000.0;       // of the output
  double paper = 203.0;       // the source's white outside the native route
  double shadows = 0.30;      // black depth (0: neutral, 0.95 at most)
  double shadow_knee = 50.0;  // end of the shadow zone
  // 1: the SDR source is placed at sdr_white (native route, the default); 0: its white at paper white.
  double adapt = 0.0;
  double sdr_white = 203.0;
  double black_lo = 0.0;
  double black_hi = 0.0;
  double sdr_gamma = 2.2;  // the exponent of the SDR BT.709 target (sdr_tm)
  // SDR output of the "anime HDR" method (sdr_tonemap): 1, the SDR image goes to PQ before the grade, the
  // grade and the HDR LUT stack work as on an HDR display of `peak` nits, then a per-shot curve brings
  // tm_white (the surfaces) to SDR white and tm_top (the shot's highlight margin) just below it.
  double sdr_tm = 0.0;
  double tm_white = 233.0;
  double tm_top = 1000.0;
  // The look: the strength of each chained LUT (.cube, on the PQ BT.2020 codes), [0] the first; 0: skipped.
  std::array<double, kLookSlots> look_mixes{};
  // The strengths of the reference look, the LUT sliders at 0: the curve of grays is drawn on it, and a
  // slider moves a gray as much as it moves the stack's (shown_gray, output_tune.h). All at 0: look_mixes.
  std::array<double, kLookSlots> look_rest{};
  double look_clean = 0.0;  // 1: the stack on the neighborhood's color, grain and steps not stretched
  // Surface white as a share of the display's peak (0.2 to 1), set by the compression (output_tune); 0: where
  // the stack puts it (around 70% of the peak), the struct's value, the tests'.
  double white_level = 0.0;
  // The scene's average luminance on the display (nits; < 0: unknown), given by the player.
  double fs_apl = -1.0;
  // The series' average luminance (the median of the known shots, nits; < 0: unknown): deep blacks.
  double fs_series = -1.0;
  // Surface lift (kAnimeLift, the same for all shots).
  double an_lift = kAnimeLift;
  double an_punch = 0.0;       // --anime-contrast: extra contrast (0: none)
  double an_chroma = 1.0;      // --anime-saturation: saturation factor (1: identity)
  double an_gamut = 0.0;       // anime gamut expansion, BT.709 toward P3 (0: none); an_vivid has its own
  bool an_vivid = false;       // with the stack: grays on one curve, colors by its light (OutputTune::grays)
  double emit_strength = 0.0;  // emitter highlights in the margin above surfaces (0: none, 1: whole)
  double emit_view = 0.0;      // 1: heat map of the emitter mask (--emitters-mask)
  friend bool operator==(const GradeParams&, const GradeParams&) = default;
};

// The nits of the source's white before the lift.
inline double source_white(const GradeParams& p) {
  return p.adapt > 0.5 ? p.sdr_white : p.paper;
}

// The chain's grade for each output; the display takes its target's (PQ or SDR).
struct GradeChoice {
  std::optional<GradeParams> pq;
  // SDR output of the "anime HDR" method: the PQ grade, brought back to SDR shot by shot (sdr_tonemap).
  std::optional<GradeParams> sdr_anime;
  friend bool operator==(const GradeChoice&, const GradeChoice&) = default;
};

struct GradeDecision {
  GradeMode mode = GradeMode::Neutral;
  GradeParams params;  // meaningful outside Neutral
};

// --- Decision ---

// The PQ grade of an SDR source, turned toward an SDR output ("anime HDR" method): sdr_tm, the bounds of the
// shot's curve (tm_white: the lifted surfaces; tm_top: the highlight margin the method gives the shot,
// according to its average brightness fs_apl), without the LUT stack (graded for the HDR display). True black
// stays: its thresholds are measured on the played output.
void sdr_tonemap(GradeParams& p);

// HDR output with stable brightness from one shot to the next: the highlight margin at the peak, whatever the
// scene's key (fs_apl unknown); the panel itself limits bright scenes. The series (fs_series) stays: it does
// not move at cuts.
void steady_hdr(GradeParams& p);

std::expected<GradeDecision, Refusal> decide_grade(const GradeSettings& settings,
                                                   const GradeContext& context);

// --- True OLED black ---

// OLED true black fitted to the source's ramp of 32 near-black steps (8-bit limited: one step is 1/219 of the
// range), measured in nits at the output, grade included, true black off.
inline constexpr int kBlackRampSteps = 32;
struct BlackThresholds {
  double lo = 0.0;
  double hi = 0.0;
  friend bool operator==(const BlackThresholds&, const BlackThresholds&) = default;
};
// black_lo halfway between the source's black (step 0) and the first step, black_hi at step `steps`
// (interpolated): black becomes 0, the first step stays visible, the toe joins the identity at `steps` steps.
// Nothing if the ramp does not rise (flat output, failed measurement).
std::optional<BlackThresholds> black_thresholds(std::span<const double> step_nits, double steps);

}  // namespace kirari::render
