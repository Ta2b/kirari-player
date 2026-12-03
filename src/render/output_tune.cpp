// Double en C++ de la sortie HDR du grade (output_tune.h) : PQ (ST 2084), pied adouci, courbe de
// compression de KWin, niveau des émetteurs et réglages de la dernière passe.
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

// Le niveau d'un code 8 bits au gamma 2,4, le blanc à 1.
double code_level(double code) {
  return std::pow(code / 255.0, 2.4);
}

// La compression de KWin sans métadonnées : de 10 000 nits de contenu vers le sommet de la courbe.
constexpr double kContentTop = 10000.0;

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
  // La luminance BT.2020 de la sortie : la pile teinte à peine les gris.
  const double pile =
      0.2627 * pq::to_nits(out[0]) + 0.6780 * pq::to_nits(out[1]) + 0.0593 * pq::to_nits(out[2]);
  const double share = toe_pile_share(toe, nits);
  return std::lerp(toe_level(toe, nits), pile, share);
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
  // v = 1 dans compress_neutral : rel × (1 + rel) / (1 + rel) = rel.
  return kContentTop * reference / kContentReferenceNits;
}

double curve_peak_for(double content_nits, double target, double reference) {
  const double k = reference / kContentReferenceNits;
  const double in_range = kContentTop * k / reference;
  const double rel = content_nits * k / reference;
  // rel × (1 + rel × v) / (1 + rel) = cible / référence, résolu en v ; v = 0 : Reinhard seul, v = 1 :
  // l'identité.
  const double v =
      rel > 0.0 ? std::clamp((target / reference * (1.0 + rel) / rel - 1.0) / rel, 0.0, 1.0) : 1.0;
  return reference * (v * in_range * in_range + in_range) / (1.0 + in_range);
}

SurfaceCurve surface_curve_for(double content_nits, double target, double reference) {
  SurfaceCurve curve{.peak = curve_peak_for(content_nits, target, reference)};
  const double reached = compress_neutral(content_nits, reference, curve.peak);
  // Sous Reinhard seul, la courbe ne descend plus : un gain sur toute la sortie prend le reste. La courbe
  // reste croissante, la teinte et l'ordre des niveaux sont gardés.
  if (reached > 0.0 && target > 0.0 && target < reached) curve.gain = target / reached;
  return curve;
}

double emitter_level(double m, double gain, double top) {
  const double v = m * gain;
  if (gain <= 1.0) return v;
  if (m >= top) return m;
  const double knee = std::max(0.65 * top, m);
  if (v <= knee) return v;
  const double room = std::max(top - knee, 1e-3);
  return knee + room * (1.0 - std::exp(-(v - knee) / room));
}

double emitter_over_surface(double m, double m_full, double gain, double top) {
  // La part d'émetteur : 0 sans montée, 1 dès un demi-diaphragme (Éclats 100 % monte un blanc de 0,53).
  const double share = gain > 1.0 ? smoothstep(0.0, 0.5, std::log2(gain)) : 0.0;
  return emitter_level(std::lerp(m, std::max(m_full, m), share), gain, top);
}

OutputTune output_tune(const GradeParams& params, std::span<const CubeLut* const> luts, double reference,
                       double panel_peak) {
  // Le blanc d'une surface avant la pile : le blanc de la source au relèvement fixe (pas celui du plan : la
  // cible ne bouge pas à chaque coupe).
  const double source_white = params.adapt > 0.5 ? params.sdr_white : params.paper;
  const double lifted = source_white * kAnimeLift;
  const LookChain chain{.luts = luts, .mixes = params.look_mixes};
  const bool pile = chain.active() && params.look_pq > 0.5;
  const double pile_white = pile ? look_neutral(chain, look_toe(lifted), lifted) : lifted;
  OutputTune tune;
  tune.curve_peak = pile ? panel_peak : identity_curve_peak(reference);
  tune.full_peak = tune.curve_peak;
  tune.white = std::min(compress_neutral(pile_white, reference, tune.curve_peak), panel_peak);
  // Le curseur « Blanc des surfaces » (100 % : là où la pile le porte) : la courbe est résolue pour rendre le
  // blanc à cette part (sous Reinhard seul, avec un gain : B10-03), tout le reste des surfaces suit la même
  // courbe. Les éclats partent du niveau qu'ils ont sous la courbe à 100 % (full_peak, B41-01) : ils gardent
  // le pic.
  // Le cran Auto : la cible en nits affichés (la référence est le blanc SDR que la passe imite).
  const double share =
      params.surface_over_reference > 0.0 && tune.white > 0.0
          ? std::clamp(params.surface_over_reference * reference / tune.white, kSurfaceShareMin, 1.0)
          : params.surface_white;
  if (pile && share < 0.999) {
    const SurfaceCurve curve = surface_curve_for(pile_white, share * tune.white, reference);
    tune.curve_peak = curve.peak;
    tune.curve_gain = curve.gain;
    tune.white = std::min(compress_neutral(pile_white, reference, tune.curve_peak) * curve.gain, panel_peak);
  }
  tune.top = panel_peak;  // pas de limiteur de scène : la dalle limite elle-même les scènes claires
  return tune;
}

}  // namespace kirari::render
