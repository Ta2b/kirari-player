// Activations des réseaux, dans l'ordre de gpu::ir::Activation et des calculs de l'interpréteur
// (lower/op_window.cpp, epilogue ; op_elementwise.cpp) : 0 aucune, 1 Relu, 2 LeakyRelu,
// 3 PRelu, 4 Sigmoid, 5 Tanh, 6 Clip, puis, pour net_unary seulement, 7 Reciprocal, 9 FakeQuantInt8
// (arrondi à la grille INT8 de l'échelle alpha, lower/int8.h ; 8 reste libre), 10 Abs,
// 11 Neg, 12 Erf. NaN suit fmin et fmax de C pour Clip.
#ifndef KIRARI_NET_ACTIVATION_GLSL
#define KIRARI_NET_ACTIVATION_GLSL

const uint kActNone = 0u;
const uint kActRelu = 1u;
const uint kActLeaky = 2u;
const uint kActPrelu = 3u;
const uint kActSigmoid = 4u;
const uint kActTanh = 5u;
const uint kActClip = 6u;
const uint kActReciprocal = 7u;
const uint kActFakeInt8 = 9u;
const uint kActAbs = 10u;
const uint kActNeg = 11u;
const uint kActErf = 12u;
const uint kActSin = 13u;  // les encodages de position de GMFlow (graphe « paire » de GMFSS)
const uint kActCos = 14u;

// x arrondi à l'entier le plus proche (pair au milieu), saturé à [-128, 127], comme round_to_int8 de
// lower/int8.h ; NaN donne 0 (clamp de GLSL ne dit rien de NaN).
float round_int8(float x) {
  if (isnan(x)) return 0.0;
  return clamp(roundEven(x), -128.0, 127.0);
}

// L'arrondi des Conv quantifiées (ConvAttrs::in_quant et out_quant, lower::quant_round) : q > 0, la
// grille INT8 d'échelle q ; 0, rien.
float net_quant(float v, float q) { return q > 0.0 ? round_int8(v / q) * q : v; }

// erf(x), formule 7.1.26 d'Abramowitz et Stegun : écart de 1,5e-7 au plus, sous l'arrondi d'un float16 et
// de l'ordre de celui du float (GLSL n'a pas d'erf).
float net_erf(float x) {
  float a = abs(x);
  float t = 1.0 / (1.0 + 0.3275911 * a);
  float p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  float r = 1.0 - p * exp(-a * a);
  return x < 0.0 ? -r : r;
}

float net_activate(uint act, float v, float alpha, float lo, float hi, float slope) {
  if (act == kActRelu) return v > 0.0 ? v : 0.0;
  if (act == kActLeaky) return v < 0.0 ? v * alpha : v;
  if (act == kActPrelu) return v < 0.0 ? v * slope : v;
  if (act == kActSigmoid) return 1.0 / (1.0 + exp(-v));
  if (act == kActReciprocal) return 1.0 / v;
  if (act == kActAbs) return abs(v);
  if (act == kActNeg) return -v;
  if (act == kActErf) return net_erf(v);
  // sin et cos de GLSL ne garantissent leur précision que sur [-π, π] : l'argument y est ramené d'abord.
  if (act == kActSin || act == kActCos) {
    const float r = v - 6.28318530718 * round(v * 0.159154943092);
    return act == kActSin ? sin(r) : cos(r);
  }
  if (act == kActFakeInt8) return round_int8(v / alpha) * alpha;
  // tanh de GLSL peut déborder par exp : au-delà de 15, tanh vaut 1 en float.
  if (act == kActTanh) return tanh(clamp(v, -15.0, 15.0));
  if (act == kActClip) {
    float low = v > lo || isnan(lo) ? v : lo;
    low = isnan(v) ? lo : low;
    return low < hi || isnan(hi) ? low : hi;
  }
  return v;
}

#endif  // KIRARI_NET_ACTIVATION_GLSL
