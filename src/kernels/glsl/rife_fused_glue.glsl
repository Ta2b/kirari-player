// La colle d'entrée d'un bloc k ≥ 1 de RIFE fusionné (28 canaux de X_k), commune à rife_fused_glue (X_k en
// mémoire) et rife_fused_glue_conv (X_k à la volée, dans la première Conv du bloc) : flot accumulé des blocs
// 0 à k-1 (DepthToSpace et Resize ×d lus à la volée, sur les Y rangés par phase), warp des images et de leurs
// encodages, instant, masque et attributs du bloc k-1, puis le Resize d'entrée du bloc (moyenne 2 × 2, ou rien
// à d = 1). Le flot et le warp ne s'évaluent que sur les pixels que cette moyenne lit. S'inclut après
// tensor.glsl et rife_fused.glsl.
#ifndef KIRARI_RIFE_FUSED_GLUE_GLSL
#define KIRARI_RIFE_FUSED_GLUE_GLSL

// Le bloc, fixé à la création du pipeline : sources lues (1 à 4), Resize d'entrée, facteur du Resize de
// sortie de chaque source. Les boucles se déroulent, le tampon de chaque source et les divisions se résolvent.
layout(constant_id = 1) const uint FLOWS = 1;
layout(constant_id = 2) const uint REDUCE = 1;
layout(constant_id = 3) const uint SCALE0 = 1;
layout(constant_id = 4) const uint SCALE1 = 1;
layout(constant_id = 5) const uint SCALE2 = 1;
layout(constant_id = 6) const uint SCALE3 = 1;

layout(std430, binding = 0) readonly buffer Input { KIRARI_TENSOR v[]; } input_planes;  // l'instant (plan 6)
// Les sources du warp rangées par pixel (rife_fused_pack.comp) : image n au mot n · h · w + pixel.
layout(std430, binding = 1) readonly buffer Sources { uvec4 v[]; } sources;
// Les sorties Y des blocs 0 à 3, rangées par phase par leur réseau (kRifeYHalves, nets/rife/fused_engine.h :
// 64 valeurs par pixel de Y, 16 par phase du DepthToSpace), en mots de 16 et de 8 octets (mêmes tampons) ; une
// source absente est liée à Y_0, jamais lue.
layout(std430, binding = 3) readonly buffer Y0 { uvec4 v[]; } y0;
layout(std430, binding = 4) readonly buffer Y1 { uvec4 v[]; } y1;
layout(std430, binding = 5) readonly buffer Y2 { uvec4 v[]; } y2;
layout(std430, binding = 6) readonly buffer Y3 { uvec4 v[]; } y3;
layout(std430, binding = 3) readonly buffer Y0Pairs { uvec2 v[]; } y0_pairs;
layout(std430, binding = 4) readonly buffer Y1Pairs { uvec2 v[]; } y1_pairs;
layout(std430, binding = 5) readonly buffer Y2Pairs { uvec2 v[]; } y2_pairs;
layout(std430, binding = 6) readonly buffer Y3Pairs { uvec2 v[]; } y3_pairs;

layout(push_constant) uniform Push {
  uint height;
  uint width;
  uint reduce;
  uint out_height;
  uint out_width;
  uint flows;    // sources 0 à flows-1 : 1 à 4
  uvec4 yh;      // hauteur de chaque Y
  uvec4 yw;      // largeur
  uvec4 scale;   // facteur du Resize de sortie de chaque bloc
} pc;

uint scale_of(uint s) {
  return s == 0u ? SCALE0 : s == 1u ? SCALE1 : s == 2u ? SCALE2 : SCALE3;
}

uvec2 y_pair(uint s, uint i) {
  if (s == 0u) return y0_pairs.v[i];
  if (s == 1u) return y1_pairs.v[i];
  if (s == 2u) return y2_pairs.v[i];
  return y3_pairs.v[i];
}

uvec4 y_quad(uint s, uint i) {
  if (s == 0u) return y0.v[i];
  if (s == 1u) return y1.v[i];
  if (s == 2u) return y2.v[i];
  return y3.v[i];
}

// DepthToSpace (CRD, 2) : Z[c][Y][X] = Y[4c + 2 (Y & 1) + (X & 1)][Y >> 1][X >> 1], soit la phase
// 2 (Y & 1) + (X & 1) du pixel (Y >> 1, X >> 1) de Y. Celui-ci est rangé au pixel de F (Y >> 2, X >> 2),
// phase spatiale 2 ((Y >> 1) & 1) + ((X >> 1) & 1) : en valeurs, 256 par pixel de F, 64 par pixel de Y et
// 16 par phase.
uint z_slot(uint s, uint zy, uint zx) {
  const uint f = (zy >> 2u) * (pc.yw[s] >> 1u) + (zx >> 2u);
  const uint spatial = 2u * ((zy >> 1u) & 1u) + ((zx >> 1u) & 1u);
  return ((f * 4u + spatial) * 4u + 2u * (zy & 1u) + (zx & 1u)) * 16u;
}

// Les canaux 0 à 3 de Z (le flot) en un point.
vec4 z_flow(uint s, uint zy, uint zx) {
  uvec2 w = y_pair(s, z_slot(s, zy, zx) / 4u);
  return vec4(unpackHalf2x16(w.x), unpackHalf2x16(w.y));
}

// Les canaux 4 à 12 de Z (masque et attributs) en un point.
void z_rest(uint s, uint zy, uint zx, out float r[9]) {
  uint slot = z_slot(s, zy, zx);
  uvec2 a = y_pair(s, slot / 4u + 1u);
  uvec4 b = y_quad(s, slot / 8u + 1u);
  vec2 v0 = unpackHalf2x16(a.x), v1 = unpackHalf2x16(a.y), v2 = unpackHalf2x16(b.x), v3 = unpackHalf2x16(b.y),
       v4 = unpackHalf2x16(b.z);
  r = float[9](v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y, v4.x);
}

// Le canal 4 de Z (le masque) en un point.
float z_mask(uint s, uint zy, uint zx) {
  return unpackHalf2x16(y_pair(s, z_slot(s, zy, zx) / 4u + 1u).x).x;
}

// Les canaux 5 à 12 de Z (attributs) en un point.
void z_attributes(uint s, uint zy, uint zx, out float r[8]) {
  uint slot = z_slot(s, zy, zx);
  uvec2 a = y_pair(s, slot / 4u + 1u);
  uvec4 b = y_quad(s, slot / 8u + 1u);
  vec2 v0 = unpackHalf2x16(a.x), v1 = unpackHalf2x16(a.y), v2 = unpackHalf2x16(b.x), v3 = unpackHalf2x16(b.y),
       v4 = unpackHalf2x16(b.z);
  r = float[8](v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y, v4.x);
}

// Resize bilinéaire demi-pixel ×scale de Z (canal c) au pixel pleine résolution (px, py), arrondi FP16.
struct Enlarge {
  uint y0;
  uint x0;
  uint y1;
  uint x1;
  float wy;
  float wx;
};

Enlarge enlarge_at(uint s, uint px, uint py) {
  uint zh = 2u * pc.yh[s];
  uint zw = 2u * pc.yw[s];
  float inv = 1.0 / float(scale_of(s));
  precise float sy = (float(py) + 0.5) * inv - 0.5;
  precise float sx = (float(px) + 0.5) * inv - 0.5;
  sy = min(max(sy, 0.0), float(zh - 1u));
  sx = min(max(sx, 0.0), float(zw - 1u));
  Enlarge e;
  e.y0 = uint(sy);
  e.x0 = uint(sx);
  e.y1 = min(e.y0 + 1u, zh - 1u);
  e.x1 = min(e.x0 + 1u, zw - 1u);
  e.wy = sy - float(e.y0);
  e.wx = sx - float(e.x0);
  return e;
}

// Le flot de la source s au pixel pleine résolution (Resize de Z), chaque canal arrondi FP16.
vec4 enlarged_flow(uint s, Enlarge e) {
  vec4 a = z_flow(s, e.y0, e.x0), b = z_flow(s, e.y0, e.x1), d = z_flow(s, e.y1, e.x0), f = z_flow(s, e.y1, e.x1);
  vec4 r;
  [[unroll]] for (uint k = 0u; k < 4u; ++k) r[k] = rounded(mix4(a[k], b[k], d[k], f[k], e.wx, e.wy));
  return r;
}

// Le texel (x, y) de l'image n et de son encodage : ses 7 canaux.
void source_texel(uint n, uint x, uint y, out float v[7]) {
  uvec4 w = sources.v[n * pc.height * pc.width + y * pc.width + x];
  vec2 a = unpackHalf2x16(w.x), b = unpackHalf2x16(w.y), c = unpackHalf2x16(w.z), d = unpackHalf2x16(w.w);
  v = float[7](a.x, a.y, b.x, b.y, c.x, c.y, d.x);
}

// Le flot accumulé au point pleine résolution (px, py) : sommes FP16 de chaque bloc, multiplié par l'échelle
// de son Resize.
void flow_at(uint px, uint py, out float fl[4]) {
  {
    vec4 z = enlarged_flow(0u, enlarge_at(0u, px, py));
    [[unroll]] for (uint k = 0u; k < 4u; ++k) fl[k] = z[k] * float(SCALE0);
  }
  [[unroll]] for (uint s = 1u; s < 4u; ++s) {
    if (s >= FLOWS) break;
    vec4 z = enlarged_flow(s, enlarge_at(s, px, py));
    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
      precise float sum = fl[k] + z[k] * float(scale_of(s));
      fl[k] = rounded(sum);
    }
  }
}

// Canaux 0 à 13 de X_k : le warp des deux images (7 canaux chacune : 3 de l'image, 4 de l'encodage).
void warped(uint px, uint py, float fl[4], out float v[14]) {
  [[unroll]] for (uint n = 0u; n < 2u; ++n) {
    FusedTap tap = pixel_tap(px, py, fl[2u * n], fl[2u * n + 1u], pc.width, pc.height);
    float a[7], b[7], d[7], f[7];
    source_texel(n, tap.x0, tap.y0, a);
    source_texel(n, tap.x1, tap.y0, b);
    source_texel(n, tap.x0, tap.y1, d);
    source_texel(n, tap.x1, tap.y1, f);
    [[unroll]] for (uint ch = 0u; ch < 7u; ++ch) {
      uint dst = ch >= 3u ? 6u + 4u * n + ch - 3u : 3u * n + ch;
      v[dst] = rounded(mix4(a[ch], b[ch], d[ch], f[ch], tap.wx, tap.wy));
    }
  }
}

// L'instant (canal 14) au point (px, py) : le plan 6 de l'entrée.
float instant(uint px, uint py) {
  return float(input_planes.v[6u * pc.height * pc.width + py * pc.width + px]);
}

// Les 28 canaux de X_k au point pleine résolution (px, py), chacun arrondi FP16 comme une sortie du graphe :
// un des points que moyenne le Resize d'entrée du bloc.
void x_point(uint px, uint py, out float v[28]) {
  float fl[4];
  flow_at(px, py, fl);
  float w[14];
  warped(px, py, fl, w);
  [[unroll]] for (uint k = 0u; k < 14u; ++k) v[k] = w[k];
  v[14] = instant(px, py);
  // Masque et attributs du dernier bloc calculé.
  {
    uint last = FLOWS - 1u;
    Enlarge e = enlarge_at(last, px, py);
    float a[9], b[9], d[9], f[9];
    z_rest(last, e.y0, e.x0, a);
    z_rest(last, e.y0, e.x1, b);
    z_rest(last, e.y1, e.x0, d);
    z_rest(last, e.y1, e.x1, f);
    [[unroll]] for (uint k = 0u; k < 9u; ++k) v[15u + k] = rounded(mix4(a[k], b[k], d[k], f[k], e.wx, e.wy));
  }
  float flow_scale = 1.0 / float(REDUCE);
  [[unroll]] for (uint k = 0u; k < 4u; ++k) v[24u + k] = rounded(fl[k] * flow_scale);
}

// Les deux moitiés de x_point, pour une colle qui ne tient qu'une moitié de X à la fois (mêmes valeurs) :
// canaux 0 à 15 (warps, instant, masque) et les canaux 24 à 27 (flot accumulé × 1 / REDUCE) ...
void x_motion(uint px, uint py, out float v[16], out float flow[4]) {
  float fl[4];
  flow_at(px, py, fl);
  float w[14];
  warped(px, py, fl, w);
  [[unroll]] for (uint k = 0u; k < 14u; ++k) v[k] = w[k];
  v[14] = instant(px, py);
  const uint last = FLOWS - 1u;
  const Enlarge e = enlarge_at(last, px, py);
  v[15] = rounded(mix4(z_mask(last, e.y0, e.x0), z_mask(last, e.y0, e.x1), z_mask(last, e.y1, e.x0),
                       z_mask(last, e.y1, e.x1), e.wx, e.wy));
  float flow_scale = 1.0 / float(REDUCE);
  [[unroll]] for (uint k = 0u; k < 4u; ++k) flow[k] = rounded(fl[k] * flow_scale);
}

// ... puis les canaux 16 à 23 (attributs du dernier bloc).
void x_attributes(uint px, uint py, out float v[8]) {
  const uint last = FLOWS - 1u;
  const Enlarge e = enlarge_at(last, px, py);
  float a[8], b[8], d[8], f[8];
  z_attributes(last, e.y0, e.x0, a);
  z_attributes(last, e.y0, e.x1, b);
  z_attributes(last, e.y1, e.x0, d);
  z_attributes(last, e.y1, e.x1, f);
  [[unroll]] for (uint k = 0u; k < 8u; ++k) v[k] = rounded(mix4(a[k], b[k], d[k], f[k], e.wx, e.wy));
}

// Le point t (0 à 3, colonnes puis lignes) que lit le Resize d'entrée pour la sortie (ox, oy).
uvec2 x_tap(uint ox, uint oy, uint t) {
  uint base = REDUCE > 1u ? REDUCE / 2u - 1u : 0u;
  return uvec2(REDUCE * ox + base + (t & 1u), REDUCE * oy + base + (t >> 1u));
}

// Les 28 canaux de X_k au point (ox, oy) de sa grille : la moyenne des points pleine résolution que lit le
// Resize d'entrée du bloc, sommés dans l'ordre des points.
void x_at(uint ox, uint oy, out float acc[28]) {
  uint taps = REDUCE > 1u ? 4u : 1u;
  [[unroll]] for (uint c = 0u; c < 28u; ++c) acc[c] = 0.0;
  for (uint t = 0u; t < taps; ++t) {
    uvec2 p = x_tap(ox, oy, t);
    float v[28];
    x_point(p.x, p.y, v);
    [[unroll]] for (uint c = 0u; c < 28u; ++c) acc[c] += v[c];
  }
  float norm = 1.0 / float(taps);
  [[unroll]] for (uint c = 0u; c < 28u; ++c) acc[c] *= norm;
}

#endif  // KIRARI_RIFE_FUSED_GLUE_GLSL
