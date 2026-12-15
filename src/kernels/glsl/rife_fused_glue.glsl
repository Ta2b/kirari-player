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

// Le point t (0 à 3, colonnes puis lignes) que lit le Resize d'entrée pour la sortie (ox, oy).
uvec2 x_tap(uint ox, uint oy, uint t) {
  uint base = REDUCE > 1u ? REDUCE / 2u - 1u : 0u;
  return uvec2(REDUCE * ox + base + (t & 1u), REDUCE * oy + base + (t >> 1u));
}

#ifdef KIRARI_RIFE_GLUE_TILE_W
// --- Relèvement des Y en mémoire partagée ---
// Comme stage_source du CUDA (nets/rife/fused.cuh) : chaque groupe relève une fois la région de chaque Y que
// lisent ses points, puis les Resize lisent la mémoire partagée au lieu de quatre lectures globales par point
// et par source. Le fichier qui inclut donne sa tuile de X (KIRARI_RIFE_GLUE_TILE_W × _H points de la grille
// de X) : les points pleine résolution qu'elle lit s'étendent sur kSpanW × kSpanH (écart entre extrêmes).
const uint kSpanW = REDUCE * (KIRARI_RIFE_GLUE_TILE_W - 1u) + (REDUCE > 1u ? 1u : 0u);
const uint kSpanH = REDUCE * (KIRARI_RIFE_GLUE_TILE_H - 1u) + (REDUCE > 1u ? 1u : 0u);
// Points de Z d'une source d'échelle s sur un écart e : au plus ⌊e / s⌋ + 3 par axe (les deux voisins du
// Resize ; bornes exactes pour des échelles en puissances de 2, celles de RIFE).
const uint kCap0 = (kSpanW / SCALE0 + 3u) * (kSpanH / SCALE0 + 3u);
const uint kCap1 = FLOWS > 1u ? (kSpanW / SCALE1 + 3u) * (kSpanH / SCALE1 + 3u) : 0u;
const uint kCap2 = FLOWS > 2u ? (kSpanW / SCALE2 + 3u) * (kSpanH / SCALE2 + 3u) : 0u;
const uint kCap3 = FLOWS > 3u ? (kSpanW / SCALE3 + 3u) * (kSpanH / SCALE3 + 3u) : 0u;
const uint kCapLast = FLOWS == 1u ? kCap0 : FLOWS == 2u ? kCap1 : FLOWS == 3u ? kCap2 : kCap3;
const uint kOff1 = kCap0;
const uint kOff2 = kOff1 + kCap1;
const uint kOff3 = kOff2 + kCap2;
const uint kOffRest = kOff3 + kCap3;
// Le flot de chaque source (8 octets par point de Z), puis le masque et les attributs de la dernière (canaux 4
// à 15, trois mots).
shared uvec2 ystage[kOffRest + 3u * kCapLast];

// La région relevée d'une source : première ligne et première colonne de Z, colonnes.
struct ZRegion {
  uint row0;
  uint col0;
  uint cols;
};
ZRegion yregion[4];

uint stage_offset(uint s) {
  return s == 0u ? 0u : s == 1u ? kOff1 : s == 2u ? kOff2 : kOff3;
}

uint stage_index(uint s, uint zy, uint zx) {
  return (zy - yregion[s].row0) * yregion[s].cols + zx - yregion[s].col0;
}

// Relève les Y que lisent les points de X de xlo à xhi (bornes comprises, sur la grille de X) : la région de
// chaque source va des voisins du premier point à ceux du dernier (enlarge_at est croissant). Tous les fils
// du groupe (t de 0 à n - 1) avant toute lecture ; l'appelant synchronise.
void stage_y(uvec2 xlo, uvec2 xhi, uint t, uint n) {
  const uvec2 lo = x_tap(xlo.x, xlo.y, 0u);
  const uvec2 hi = x_tap(xhi.x, xhi.y, REDUCE > 1u ? 3u : 0u);
  [[unroll]] for (uint s = 0u; s < 4u; ++s) {
    if (s >= FLOWS) break;
    const Enlarge a = enlarge_at(s, lo.x, lo.y);
    const Enlarge b = enlarge_at(s, hi.x, hi.y);
    yregion[s] = ZRegion(a.y0, a.x0, b.x1 - a.x0 + 1u);
    const uint cols = b.x1 - a.x0 + 1u;
    const uint total = (b.y1 - a.y0 + 1u) * cols;
    for (uint i = t; i < total; i += n) {
      const uint slot = z_slot(s, a.y0 + i / cols, a.x0 + i % cols);
      ystage[stage_offset(s) + i] = y_pair(s, slot / 4u);
      if (s == FLOWS - 1u) {
        const uvec4 q = y_quad(s, slot / 8u + 1u);
        ystage[kOffRest + 3u * i] = y_pair(s, slot / 4u + 1u);
        ystage[kOffRest + 3u * i + 1u] = q.xy;
        ystage[kOffRest + 3u * i + 2u] = q.zw;
      }
    }
  }
}

// Les canaux 0 à 3 de Z (le flot) en un point.
vec4 z_flow(uint s, uint zy, uint zx) {
  uvec2 w = ystage[stage_offset(s) + stage_index(s, zy, zx)];
  return vec4(unpackHalf2x16(w.x), unpackHalf2x16(w.y));
}

// Les canaux 4 à 12 de Z (masque et attributs) de la dernière source en un point.
void z_rest(uint s, uint zy, uint zx, out float r[9]) {
  const uint at = kOffRest + 3u * stage_index(s, zy, zx);
  uvec2 a = ystage[at], b = ystage[at + 1u], c = ystage[at + 2u];
  vec2 v0 = unpackHalf2x16(a.x), v1 = unpackHalf2x16(a.y), v2 = unpackHalf2x16(b.x), v3 = unpackHalf2x16(b.y),
       v4 = unpackHalf2x16(c.x);
  r = float[9](v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y, v4.x);
}
#else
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
#endif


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

// Les 28 canaux de X_k au point pleine résolution (px, py), chacun arrondi FP16 comme une sortie du graphe :
// un des points que moyenne le Resize d'entrée du bloc.
void x_point(uint px, uint py, out float v[28]) {
  uint plane = pc.height * pc.width;
  uint i = py * pc.width + px;
  // Flot accumulé : sommes FP16 de chaque bloc, multiplié par l'échelle de son Resize.
  float fl[4];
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
  // Warp des deux images (7 canaux chacune : 3 de l'image, 4 de l'encodage).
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
  v[14] = float(input_planes.v[6u * plane + i]);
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
