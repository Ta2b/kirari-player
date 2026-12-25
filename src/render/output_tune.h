// What the grade's HDR output renders, without a GPU: surface white and the black toe. The grade's table does
// the same computation (shaders/grade-table.glsl); this file is its C++ double, to set its values and for the
// tests.
//
// The LUT stack is tuned by eye under the compression KWin applied without metadata: the table applies the
// same curve, from 10,000 nits toward a top set for a surface's white to come out at the "Surface white"
// setting, a share of the peak (GradeParams::white_level) never under the reference white, wherever the
// stack's sliders carry it. Without that setting (0, the tests), the top is the display's peak and the white
// comes out where the stack puts it, around 70% of it.
// True black for pure black (below about RGB 4), softened toe above it to keep night scenes.
// Above the toe, grays follow one curve up to the source's white (GradeParams::an_vivid, GrayCurve): the
// stack and the compression alone made waves of it.
#pragma once

#include <array>
#include <optional>
#include <span>

#include "render/cube_lut.h"
#include "render/grade_params.h"

namespace kirari::render {

// Nits of a PQ code (ST 2084) and its inverse.
namespace pq {
double to_nits(double code);
double from_nits(double nits);
}  // namespace pq

// The softened toe of the HDR stack, on the RGB maximum before the stack (nits). The thresholds are the 8-bit
// codes of a source at gamma 2.4, its white at `white` nits (the lifted white: sdr_white × kAnimeLift).
struct LookToe {
  double black = 0.0;  // RGB 4: below, 0
  double full = 0.0;   // RGB 8: the whole toe
  double mid = 0.0;    // RGB 32: the stack starts taking back its share
  double join = 0.0;   // RGB 48: the stack alone
};
inline constexpr double kToeExponent = 1.3;  // slope of the toe in log (the stack's: 2)
LookToe look_toe(double white);
// The toe level for an RGB maximum `m`, and the stack's share (0: the toe alone, 1: the stack alone).
double toe_level(const LookToe& toe, double m);
double toe_pile_share(const LookToe& toe, double m);
// A gray of `nits` passed through the stack (PQ codes, each LUT read trilinearly) and the toe: its nits.
double look_neutral(const LookChain& chain, const LookToe& toe, double nits);

// The gray (nits) the stack and its toe render at `nits`: the inverse of look_neutral.
double look_light(const LookChain& chain, const LookToe& toe, double nits);

// The share the black toe of the anime pass takes from black: the setting, according to the series' average
// luminance.
double black_depth(const GradeParams& params);

// The strengths of the reference look: look_rest, or look_mixes where it is all at 0.
const std::array<double, kLookSlots>& rest_mixes(const GradeParams& params);

// The compression toward the display on a gray: `content_nits` (PQ signal) rendered in displayed nits, for
// the compositor's reference white `reference` and the top `curve_peak` of the curve (displayed nits).
double compress_neutral(double content_nits, double reference, double curve_peak);
// The top of the curve that compresses nothing (the identity) for the reference white `reference`.
double identity_curve_peak(double reference);

// The top of the curve that renders `content_nits` at `target` displayed nits. Clamped: never below the
// Reinhard-alone curve (target too low), never above the identity (nothing is compressed).
double curve_peak_for(double content_nits, double target, double reference);
// The curve that renders `content_nits` at `target` displayed nits, without an end stop: the top from
// curve_peak_for, then, below Reinhard alone, a gain (< 1) on the whole output: a panel whose peak is under
// the reference white.
struct SurfaceCurve {
  double peak = 1000.0;  // top of the curve, displayed nits
  double gain = 1.0;     // factor on the curve's output: 1, except below Reinhard alone
};
SurfaceCurve surface_curve_for(double content_nits, double target, double reference);

// The rise of the source's white where grays follow their curve: 400 nits become 600.
inline constexpr double kTopRise = 1.5;
// The curve of grays between the toe and the source's white. The stack and the compression alone gave them a
// local contrast (the slope in log) of 0.9 at RGB 100, 2.5 at RGB 160 and 1.0 at RGB 210: a face indoors
// stayed at its SDR level, and a gradient of skin or sky took steps 2.6 times the source's. Here the slope
// goes in a straight line from kGraySlope to what carries the white to `top`, 1.4 with the default settings.
struct GrayCurve {
  double light = 0.0;  // where the curve leaves the toe (RGB 40), nits before the look
  double from = 0.0;   // what the reference look and its compression make of it, displayed nits
  double white = 0.0;  // the source's white after the anime pass
  double top = 0.0;    // what it becomes, displayed nits; 0: no curve
  // The compression of the reference look (GradeParams::look_rest), like OutputTune's.
  double rest_peak = 0.0;
  double rest_gain = 1.0;
  friend bool operator==(const GrayCurve&, const GrayCurve&) = default;
};
inline constexpr double kGraySlope = 1.12;
// A gray of `light` nits before the look on the curve, displayed nits; `shown`: what the reference look and
// its compression make of it, which the curve replaces little by little from RGB 40 to RGB 87.
double curved_gray(const GrayCurve& curve, double light, double shown);

// The settings of the compression for a grade, the LUTs of its stack (their strengths are in
// params.look_mixes; none: no stack) and the display. With the stack, the curve goes toward the display's
// peak; without it, an image that the stack did not raise is not compressed.
struct OutputTune {
  double curve_peak = 1000.0;  // top of the compression curve, displayed nits
  double curve_gain = 1.0;     // factor on the curve's output (SurfaceCurve::gain)
  double white = 700.0;        // a surface's white on the display, displayed nits
  GrayCurve grays;
  // An all-white frame (the announced MaxFALL).
  double brightest() const { return grays.top > 0.0 ? grays.top : white; }
  double reference = 203.0;  // the display it is set for: its reference white and its peak
  double panel_peak = 1000.0;
  friend bool operator==(const OutputTune&, const OutputTune&) = default;
};
OutputTune output_tune(const GradeParams& params, std::span<const CubeLut* const> luts, double reference,
                       double panel_peak);

// A gray of `light` nits before the look, displayed nits: the look, the compression, the curve of grays. The
// sliders of the LUTs move it as they move the look.
double shown_gray(const GradeParams& params, std::span<const CubeLut* const> luts, const OutputTune& tune,
                  double light);

// A gray of the source (nits, its white at 203) through the whole HDR10 grade: the anime pass, the stack and
// its toe, the true black, the compression (nothing: skipped). In nits of the PQ signal.
double grade_neutral(const GradeParams& params, std::span<const CubeLut* const> luts,
                     const std::optional<OutputTune>& tune, double nits);

}  // namespace kirari::render
