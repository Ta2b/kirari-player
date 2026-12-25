// C++ double of the grade's HDR output (output_tune.h): PQ (ST 2084), softened toe, KWin's compression curve
// and its settings.
#include "render/output_tune.h"

#include <algorithm>
#include <cmath>

#include "render/display_model.h"

namespace kirari::render {
namespace {

double smoothstep(double lo, double hi, double x) {
  const double t = std::clamp((x - lo) / (hi - lo), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

// The level of an 8-bit code at gamma 2.4, white at 1.
double code_level(double code) {
  return std::pow(code / 255.0, 2.4);
}

// KWin's compression without metadata: from 10,000 nits of content toward the top of the curve.
constexpr double kContentTop = 10000.0;

// The curve of grays leaves the toe at RGB 40, and has replaced the stack at 6.5 times its light, RGB 87.
constexpr double kGrayStart = 40.0;
constexpr double kGrayBlend = 6.5;

// The strengths of the reference look.
const std::array<double, kLookSlots>& rest_mixes(const GradeParams& p) {
  return std::ranges::any_of(p.look_rest, [](double mix) { return mix > 0.0; }) ? p.look_rest : p.look_mixes;
}

// The anime pass on a gray (kg_anime, shaders/grade-pass.glsl): lift, deep blacks, punch, shoulder.
double anime_neutral(const GradeParams& p, double nits) {
  double c = nits * p.an_lift;
  if (c < p.shadow_knee) {
    const double u = 1.0 - c / p.shadow_knee;
    c *= 1.0 - black_depth(p) * u * u;
  }
  if (c > 1e-4 && p.an_punch != 0.0) {
    const double pivot = 0.4 * source_white(p);
    const double x = c / pivot;
    c = pivot * std::pow(x, 1.0 + p.an_punch * std::lerp(0.40, 0.55, smoothstep(0.7, 1.4, x)));
  }
  const double knee = 0.80 * p.peak;
  if (c <= knee) return c;
  const double room = p.peak - knee;
  return knee + room * (1.0 - std::exp(-(c - knee) / room));
}

}  // namespace

double pq::to_nits(double code) {
  const double p = std::pow(std::clamp(code, 0.0, 1.0), 1.0 / 78.84375);
  return 10000.0 * std::pow(std::max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578125);
}

double pq::from_nits(double nits) {
  const double q = std::pow(std::clamp(nits / 10000.0, 0.0, 1.0), 0.1593017578125);
  return std::pow((0.8359375 + 18.8515625 * q) / (1.0 + 18.6875 * q), 78.84375);
}

LookToe look_toe(double white) {
  return {.black = code_level(4.0) * white,
          .full = code_level(8.0) * white,
          .mid = code_level(32.0) * white,
          .join = code_level(48.0) * white};
}

double toe_level(const LookToe& toe, double m) {
  if (!(m > 0.0) || !(toe.join > 0.0)) return 0.0;
  return toe.join * std::pow(m / toe.join, kToeExponent) * smoothstep(toe.black, toe.full, m);
}

double toe_pile_share(const LookToe& toe, double m) {
  if (!(toe.join > 0.0) || m >= toe.join) return 1.0;
  if (!(m > 0.0)) return 0.0;
  return smoothstep(std::log(toe.mid), std::log(toe.join), std::log(m));
}

double look_neutral(const LookChain& chain, const LookToe& toe, double nits) {
  const auto code = static_cast<float>(pq::from_nits(nits));
  const std::array<float, 3> out = sample_chain(chain, {code, code, code});
  // The output's BT.2020 luminance: the stack barely tints grays.
  const double pile =
      0.2627 * pq::to_nits(out[0]) + 0.6780 * pq::to_nits(out[1]) + 0.0593 * pq::to_nits(out[2]);
  const double share = toe_pile_share(toe, nits);
  return std::lerp(toe_level(toe, nits), pile, share);
}

double look_light(const LookChain& chain, const LookToe& toe, double nits) {
  double lo = 0.0;
  double hi = 10000.0;
  for (int i = 0; i < 48; ++i) {
    const double middle = 0.5 * (lo + hi);
    (look_neutral(chain, toe, middle) < nits ? lo : hi) = middle;
  }
  return hi;
}

double black_depth(const GradeParams& p) {
  // Series not known yet: 26 nits, a rather dark one, so that a night at the start keeps its detail.
  const double series =
      std::clamp((p.fs_series >= 0.0 ? p.fs_series : 0.13 * p.sdr_white) / p.sdr_white, 0.0, 1.0);
  return p.shadows * smoothstep(0.03, 0.40, series);
}

double compress_neutral(double content_nits, double reference, double curve_peak) {
  const double k = reference / kContentReferenceNits;
  const double rel = std::max(content_nits * k / reference, 0.0);
  const double in_range = kContentTop * k / reference;
  const double out_range = curve_peak / reference;
  const double v = (out_range * (1.0 + in_range) - in_range) / (in_range * in_range);
  return rel * (1.0 + rel * v) / (1.0 + rel) * reference;
}

double identity_curve_peak(double reference) {
  // v = 1 in compress_neutral: rel × (1 + rel) / (1 + rel) = rel.
  return kContentTop * reference / kContentReferenceNits;
}

double curve_peak_for(double content_nits, double target, double reference) {
  const double k = reference / kContentReferenceNits;
  const double in_range = kContentTop * k / reference;
  const double rel = content_nits * k / reference;
  // rel × (1 + rel × v) / (1 + rel) = target / reference, solved for v; v = 0: Reinhard alone, v = 1: the
  // identity.
  const double v =
      rel > 0.0 ? std::clamp((target / reference * (1.0 + rel) / rel - 1.0) / rel, 0.0, 1.0) : 1.0;
  return reference * (v * in_range * in_range + in_range) / (1.0 + in_range);
}

SurfaceCurve surface_curve_for(double content_nits, double target, double reference) {
  SurfaceCurve curve{.peak = curve_peak_for(content_nits, target, reference)};
  const double reached = compress_neutral(content_nits, reference, curve.peak);
  // Below Reinhard alone, the curve no longer goes down: a gain on the whole output takes the rest. The curve
  // stays increasing, hue and the order of levels are kept.
  if (reached > 0.0 && target > 0.0 && target < reached) curve.gain = target / reached;
  return curve;
}

double curved_gray(const GrayCurve& curve, double light, double shown) {
  if (light <= curve.light || !(shown > 0.0)) return shown;
  const double at = std::log(light / curve.light);
  const double whole = std::log(curve.white / curve.light);
  const double mean = std::log(curve.top / curve.from) / whole;
  const double curved = std::log(curve.from) + at * (kGraySlope + (mean - kGraySlope) * at / whole);
  return std::exp(std::lerp(std::log(shown), curved, smoothstep(0.0, std::log(kGrayBlend), at)));
}

OutputTune output_tune(const GradeParams& params, std::span<const CubeLut* const> luts, double reference,
                       double panel_peak) {
  // A surface's white before the stack: the source's white at the fixed lift (not the shot's: the target does
  // not move at each cut).
  const double lifted = source_white(params) * kAnimeLift;
  const LookChain chain{.luts = luts, .mixes = params.look_mixes};
  const bool pile = chain.active();
  const double pile_white = pile ? look_neutral(chain, look_toe(lifted), lifted) : lifted;
  OutputTune tune{.reference = reference, .panel_peak = panel_peak};
  tune.curve_peak = pile ? panel_peak : identity_curve_peak(reference);
  tune.white = std::min(compress_neutral(pile_white, reference, tune.curve_peak), panel_peak);
  // The "Surface white" slider, as a share of the peak: the curve is solved to render white at this level,
  // all other surfaces follow the same curve. Lower than the stack, below Reinhard alone, with a gain;
  // higher, the curve relaxes toward the identity, and what passes the peak is clipped (kwin_peak). Never
  // under the reference white, as long as the panel reaches it: on a dim display, a share of the peak would
  // make the image's white darker than the desktop's.
  double target = params.white_level * panel_peak;
  if (target > 0.0 && reference < panel_peak) target = std::max(target, reference);
  if (pile && target > 0.0 && std::abs(target - tune.white) > 0.5) {
    const SurfaceCurve curve = surface_curve_for(pile_white, target, reference);
    tune.curve_peak = curve.peak;
    tune.curve_gain = curve.gain;
    tune.white = std::min(compress_neutral(pile_white, reference, tune.curve_peak) * curve.gain, panel_peak);
  }
  if (pile && params.an_vivid) {
    GradeParams rest = params;
    rest.look_mixes = rest_mixes(params);
    rest.an_vivid = false;
    const OutputTune at_rest =
        rest.look_mixes == params.look_mixes ? tune : output_tune(rest, luts, reference, panel_peak);
    const double start = code_level(kGrayStart) * lifted;
    const double brightest = anime_neutral(params, source_white(params));
    tune.grays = {.light = start,
                  .from = shown_gray(rest, luts, at_rest, start),
                  .white = brightest,
                  .top = std::min(kTopRise * std::min(shown_gray(rest, luts, at_rest, brightest), panel_peak),
                                  panel_peak),
                  .rest_peak = at_rest.curve_peak,
                  .rest_gain = at_rest.curve_gain};
  }
  return tune;
}

double shown_gray(const GradeParams& params, std::span<const CubeLut* const> luts, const OutputTune& tune,
                  double light) {
  const auto through = [&](const std::array<double, kLookSlots>& mixes, double peak, double gain) {
    const LookChain chain{.luts = luts, .mixes = mixes};
    const double looked =
        chain.active() ? look_neutral(chain, look_toe(source_white(params) * kAnimeLift), light) : light;
    return compress_neutral(looked, tune.reference, peak) * gain;
  };
  const double shown = through(params.look_mixes, tune.curve_peak, tune.curve_gain);
  const GrayCurve& grays = tune.grays;
  if (grays.top <= 0.0 || light <= grays.light) return shown;
  const std::array<double, kLookSlots> rest = rest_mixes(params);
  if (rest == params.look_mixes) return curved_gray(grays, light, shown);
  const double at_rest = through(rest, grays.rest_peak, grays.rest_gain);
  return at_rest > 0.0 ? curved_gray(grays, light, at_rest) * shown / at_rest : shown;
}

double grade_neutral(const GradeParams& params, std::span<const CubeLut* const> luts,
                     const std::optional<OutputTune>& tune, double nits) {
  const double light = anime_neutral(params, nits);
  const LookChain chain{.luts = luts, .mixes = params.look_mixes};
  const double looked =
      chain.active() ? look_neutral(chain, look_toe(source_white(params) * kAnimeLift), light) : light;
  const double black =
      params.black_hi > params.black_lo ? smoothstep(params.black_lo, params.black_hi, looked) : 1.0;
  if (!tune) return looked * black;
  return std::min(shown_gray(params, luts, *tune, light) * black, tune->panel_peak) * kContentReferenceNits /
         tune->reference;
}

}  // namespace kirari::render
