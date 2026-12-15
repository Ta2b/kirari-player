// TemporalFix fusionné sous Vulkan (kernels/spec/tfix_fused.h, docs/temporalfix.md) : les briques communes aux
// noyaux tfix_fused_*.comp, portage de gpu/nvidia/nets/tfix (tfix_fused.cuh, tfix_glue.cuh) aux mêmes arrondis
// FP16. Les sept images de la fenêtre et leurs sept tampons gardés sont liés un par un (bindings 0 à 6 et 7 à
// 13) et lus par un aiguillage sur la position r, uniforme dans un groupe ; la zone du moteur (X_b, Y_b, tête,
// masque, sortie du réseau) au binding 14, la sortie au 15. Les sorties des blocs et de la tête sont en plans,
// l'appui k au décalage k · canaux · plan ; leurs entrées aussi, sauf celles que la Conv du morceau lit en Nhwc16
// (kHwc), rangées par pixel au pas de 16 ou 32 canaux, ceux en trop à zéro.
#ifndef KIRARI_TFIX_FUSED_GLSL
#define KIRARI_TFIX_FUSED_GLSL

#include "half.glsl"

#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_16bit_storage : require

const int kTfixSupports = 6;
const int kTfixCenter = 3;
const int kTfixImage = 3;
const int kTfixTraits = 4;
const int kTfixPyramid = 7;
const int kTfixX0 = 15;
const int kTfixX = 26;
const int kTfixY = 11;
const int kTfixConf = 25;

const int kSupportFrame[6] = int[6](0, 1, 2, 4, 5, 6);
const float kTime[6] = float[6](-1.0, -0.66650390625, -0.333251953125, 0.333251953125, 0.66650390625, 1.0);

// La fenêtre, en éléments float16 (TfixPacked, TfixLayout) : ce que l'hôte pousse (moteur Vulkan).
layout(push_constant) uniform Shape {
  int height;  // le réseau
  int width;
  int half_size;  // 1 : demi-taille (image moyennée dans le tampon gardé, sortie reportée sur l'image entière)
  int level;      // la colle : niveau 1 ou 2
  uint image;     // TfixPacked
  uint traits;
  uint pyramid[3];
  uint x[3];  // TfixLayout
  uint y[3];
  uint conf_in;
  uint mask_half;
  uint conf_out;
  uint net_out;
  int lh[3];
  int lw[3];
  int yh[3];
  int yw[3];
} s;

layout(std430, binding = 0) readonly buffer F0 { float16_t v[]; } f0;
layout(std430, binding = 1) readonly buffer F1 { float16_t v[]; } f1;
layout(std430, binding = 2) readonly buffer F2 { float16_t v[]; } f2;
layout(std430, binding = 3) readonly buffer F3 { float16_t v[]; } f3;
layout(std430, binding = 4) readonly buffer F4 { float16_t v[]; } f4;
layout(std430, binding = 5) readonly buffer F5 { float16_t v[]; } f5;
layout(std430, binding = 6) readonly buffer F6 { float16_t v[]; } f6;
layout(std430, binding = 7) readonly buffer R0 { float16_t v[]; } r0;
layout(std430, binding = 8) readonly buffer R1 { float16_t v[]; } r1;
layout(std430, binding = 9) readonly buffer R2 { float16_t v[]; } r2;
layout(std430, binding = 10) readonly buffer R3 { float16_t v[]; } r3;
layout(std430, binding = 11) readonly buffer R4 { float16_t v[]; } r4;
layout(std430, binding = 12) readonly buffer R5 { float16_t v[]; } r5;
layout(std430, binding = 13) readonly buffer R6 { float16_t v[]; } r6;
layout(std430, binding = 14) buffer Zone { float16_t v[]; } zone;
// La zone par 16 et par 4 octets : un point rangé par pixel s'écrit d'un bloc (store_point), le flot d'entrée
// d'un bloc se lit par paire (flow_in). Un fil par canal écrivait 2 octets au pas du point (32 ou 64 octets),
// éparpillés, comme le CUDA l'avait noté (tfix_fused.cuh, store_point) : fenêtre 1080p en pleine taille, RTX
// 4070 Ti, colle du bloc 2 2,82 → 0,82 ms, entrée de la tête 3,06 → 1,20 ms.
layout(std430, binding = 14) writeonly buffer ZoneBlocks { uvec4 v[]; } zone_blocks;
layout(std430, binding = 14) readonly buffer ZonePairs { uint v[]; } zone_pairs;
layout(std430, binding = 15) writeonly buffer Out { float16_t v[]; } out_image;

// Le tampon gardé de la position r de la fenêtre, à l'élément i.
float feature(int r, uint i) {
  switch (r) {
    case 0: return float(f0.v[i]);
    case 1: return float(f1.v[i]);
    case 2: return float(f2.v[i]);
    case 3: return float(f3.v[i]);
    case 4: return float(f4.v[i]);
    case 5: return float(f5.v[i]);
    default: return float(f6.v[i]);
  }
}

// L'image de travail de la position r.
float rgb(int r, uint i) {
  switch (r) {
    case 0: return float(r0.v[i]);
    case 1: return float(r1.v[i]);
    case 2: return float(r2.v[i]);
    case 3: return float(r3.v[i]);
    case 4: return float(r4.v[i]);
    case 5: return float(r5.v[i]);
    default: return float(r6.v[i]);
  }
}

// L'image du réseau de la position r : l'image de travail, ou en demi-taille l'image moyennée gardée.
float net_image(int r, uint i) {
  return s.half_size != 0 ? feature(r, s.image + i) : rgb(r, i);
}

// Le niveau l de la pyramide de la position r (7 plans : image puis traits).
float pyramid(int r, int level, uint i) {
  return feature(r, s.pyramid[level] + i);
}

float zone_at(uint i) {
  return float(zone.v[i]);
}

// Les entrées rangées par pixel (kernels::tfix_layout) : X_b au bit b, l'entrée de la tête au bit 3. La Conv
// du morceau les lit sans copie ; elle lit aussi les canaux en trop (poids nuls, mais 0 · NaN ferait NaN).
layout(constant_id = 0) const uint kHwc = 0u;
const uint kHwcConf = 8u;

// Le pas d'un pixel par pixel, 16 ou 32 (kernels::tfix_in_ld).
uint hwc_pitch(int channels) {
  return uint((channels + 15) / 16 * 16);
}

// L'élément du canal c de X_b, à l'appui k et au point at d'un niveau de plane points.
uint x_index(int b, int k, int c, uint at, uint plane) {
  const int channels = b == 0 ? kTfixX0 : kTfixX;
  if ((kHwc & (1u << uint(b))) != 0u) return s.x[b] + (uint(k) * plane + at) * hwc_pitch(channels) + uint(c);
  return s.x[b] + uint(k * channels + c) * plane + at;
}

// Un point d'une entrée de Conv en cours d'écriture (X_b, entrée de la tête). Par pixel (hwc) : ses canaux
// gardés par paires de demis, ceux en trop à zéro, puis écrits en blocs de 16 octets au pas hwc_pitch
// (store_point) ; first, l'élément du canal 0, est alors multiple de 8 (débuts de la zone alignés,
// tfix_layout). En plans : chaque canal écrit tout de suite (first + c · plane), contigu d'un fil à l'autre.
// Les canaux sont des constantes (boucles déroulées) : les paires restent dans les registres.
struct Point {
  bool hwc;
  uint first;
  uint plane;
  uint pairs[16];
};

Point point_at(bool hwc, uint first, uint plane) {
  Point p;
  p.hwc = hwc;
  p.first = first;
  p.plane = plane;
  [[unroll]] for (int i = 0; i < 16; ++i) p.pairs[i] = 0u;
  return p;
}

void put(inout Point p, int c, float v) {
  if (!p.hwc) {
    zone.v[p.first + uint(c) * p.plane] = float16_t(v);
    return;
  }
  p.pairs[c >> 1] |= (c & 1) == 0 ? packHalf2x16(vec2(v, 0.0)) : packHalf2x16(vec2(0.0, v));
}

void store_point(Point p, int channels) {
  if (!p.hwc) return;
  const uint blocks = hwc_pitch(channels) / 8u;
  [[unroll]] for (uint q = 0u; q < 4u; ++q) {
    if (q < blocks) {
      zone_blocks.v[p.first / 8u + q] =
          uvec4(p.pairs[4u * q], p.pairs[4u * q + 1u], p.pairs[4u * q + 2u], p.pairs[4u * q + 3u]);
    }
  }
}

// Le point at de X_b à l'appui k.
Point x_point(int b, int k, uint at, uint plane) {
  return point_at((kHwc & (1u << uint(b))) != 0u, x_index(b, k, 0, at, plane), plane);
}

// Le canal 24 + c (c = 0 ou 1) de X_b, le flot d'entrée du bloc b, au point at : par pixel, la paire lue en
// 4 octets.
float flow_in(int b, int k, int c, uint at, uint plane) {
  const uint i = x_index(b, k, 24, at, plane);
  if ((kHwc & (1u << uint(b))) != 0u) return unpackHalf2x16(zone_pairs.v[i / 2u])[c];
  return zone_at(i + uint(c) * plane);
}

float rounded(float v) {
  return half_rounded(v);
}

// Le Resize demi-pixel du graphe (warp::coarse_axis) : les deux voisins et le poids d'un point p de la grille
// d'arrivée, dans la grille de départ de n points.
struct Axis {
  int i0;
  int i1;
  float w;
};

Axis coarse_axis(int p, float inv_scale, int n) {
  precise float c = (float(p) + 0.5) * inv_scale - 0.5;
  c = min(max(c, 0.0), float(n - 1));
  Axis a;
  a.i0 = int(c);
  a.i1 = min(a.i0 + 1, n - 1);
  a.w = c - float(a.i0);
  return a;
}

Axis resize_axis(int p, int n_in, int n_out) {
  return coarse_axis(p, float(n_in) / float(n_out), n_in);
}

float lerp2(float a, float b, float c, float e, Axis x, Axis y) {
  return (a * (1.0 - x.w) + b * x.w) * (1.0 - y.w) + (c * (1.0 - x.w) + e * x.w) * y.w;
}

// GridSample bilinéaire à zéros dehors (tfix::zero_tap) : quatre voisins, leurs poids nuls dehors, et leur
// somme (le GridSample d'un plan de uns).
struct ZeroTap {
  uint index[4];
  float weight[4];
  float valid;
};

ZeroTap zero_tap(float px, float py, int height, int width) {
  px = min(max(px, -2.0), float(width) + 1.0);
  py = min(max(py, -2.0), float(height) + 1.0);
  const float fx = floor(px);
  const float fy = floor(py);
  const int x0 = int(fx);
  const int y0 = int(fy);
  const float ax = px - fx;
  const float ay = py - fy;
  ZeroTap t;
  t.valid = 0.0;
  for (int i = 0; i < 4; ++i) {
    const int x = x0 + (i & 1);
    const int y = y0 + (i >> 1);
    const bool inside = x >= 0 && x < width && y >= 0 && y < height;
    const float w = ((i & 1) != 0 ? ax : 1.0 - ax) * ((i >> 1) != 0 ? ay : 1.0 - ay);
    t.index[i] = inside ? uint(y * width + x) : 0u;
    t.weight[i] = inside ? w : 0.0;
    t.valid += t.weight[i];
  }
  return t;
}

float sigmoid(float x) {
  return 1.0 / (1.0 + exp(-x));
}

// Le flou binomial 5 × 5 suivi de la réduction ×2 exacte (niveau 2) : un noyau séparable de six points.
float half_kernel(int i) {
  const float k[6] = float[6](1.0 / 32.0, 5.0 / 32.0, 10.0 / 32.0, 10.0 / 32.0, 5.0 / 32.0, 1.0 / 32.0);
  return k[i];
}

// Flot x, flot y et masque du bloc 2 de l'appui k au point (qy, qx) du niveau 2 (Y2 agrandi, plus le flot
// d'entrée de X2).
void last_at(int k, int qy, int qx, out float v[3]) {
  const int yh = s.yh[2];
  const int yw = s.yw[2];
  const int h2 = s.lh[2];
  const int w2 = s.lw[2];
  const Axis bx = resize_axis(qx, yw, w2);
  const Axis by = resize_axis(qy, yh, h2);
  const uint yplane = uint(yh * yw);
  const uint ybase = s.y[2] + uint(k * kTfixY) * yplane;
  [[unroll]] for (int c = 0; c < 3; ++c) {
    const uint b = ybase + uint(c) * yplane;
    v[c] = lerp2(zone_at(b + uint(by.i0 * yw + bx.i0)), zone_at(b + uint(by.i0 * yw + bx.i1)),
                 zone_at(b + uint(by.i1 * yw + bx.i0)), zone_at(b + uint(by.i1 * yw + bx.i1)), bx, by);
  }
  const uint q = uint(qy * w2 + qx);
  v[0] += flow_in(2, k, 0, q, uint(h2 * w2));
  v[1] += flow_in(2, k, 1, q, uint(h2 * w2));
}

#endif  // KIRARI_TFIX_FUSED_GLSL
