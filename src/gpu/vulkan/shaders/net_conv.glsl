// Conv 2D directe, générique : groupes, dilatation, pas, marges, biais, résiduel et activation
// fondus (gpu::ir::Epilogue : biais, puis résiduel, puis activation ; RESIDUAL 2, la porte de
// SPAN, multiplie la sortie activée par x + r au lieu d'ajouter r avant ; SPACE > 1 écrit chaque
// valeur à sa place après un DepthToSpace). Chaque invocation calcule
// PIX pixels voisins d'une ligne de sortie pour QUADS × 4 canaux d'un même groupe ; un groupe de
// travail couvre WG × PIX pixels d'une ligne. PIX > 1 lit chaque poids une fois pour PIX pixels
// (et les colonnes d'entrée communes à deux pixels voisins une fois du cache), au prix de
// registres : l'autotuner tranche. Les poids sont rangés par l'hôte en [groupe × bloc][kh][kw][cin][4 × QUADS]
// (net/weights.cpp), lus en vec4 identiques pour tout le groupe de travail.
// Variante « _f16 » : tenseurs float16 permis, calcul en float. Variante « _f16p » (KIRARI_CONV_PACKED,
// fp16 de calcul) : poids float16, produits en f16vec4 sommés par paquets de FLUSH canaux (16 par défaut, 8
// par uvec4 lu dans le chemin VEC), puis ajoutés en float. Une entrée float16 en Nhwc16 sans groupes (VEC) se
// lit par uvec4, huit canaux d'un pixel par lecture. IN_Q et OUT_Q : arrondi de l'entrée et du résultat
// (ConvAttrs::in_quant et out_quant ; > 0 grille INT8 de cette échelle, net_quant).
// Sortie float16 en Nhwc16 (WIDE) : un quad par écriture de 8 octets, deux quads voisins par une de 16 en fp16
// empaqueté (les lignes des épilogues CUDA) ; même conversion que to_half, donc les mêmes bits.
// Référence : lower/op_window.cpp (eval_conv).
#include "net_tensor.glsl"
#include "net_activation.glsl"
#ifdef KIRARI_CONV_PACKED
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : require
#endif
#ifdef KIRARI_CONV_TILED
#extension GL_EXT_control_flow_attributes : require
#endif
#ifdef KIRARI_CONV_DOT2
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#ifdef KIRARI_DOT2_GLSL
// Deux produits de float16, exacts en float, ajoutés à une somme float, écrits en GLSL : le compilateur d'AMD
// (LLPC de Radeon GPU Analyzer 2.15, RDNA 3) en fait un v_dot2acc_f32_f16 ; ACO non (des v_fma_mix_f32).
float fdot2_mix(f16vec2 a, f16vec2 b, float acc) {
  return fma(float(a.x), float(b.x), fma(float(a.y), float(b.y), acc));
}
#else
#extension GL_EXT_spirv_intrinsics : require
// OpFDot2MixAcc32VALVE (SPV_VALVE_mixed_float_dot_product, capacité DotProductFloat16AccFloat32VALVE) : la même
// opération, par GL_EXT_spirv_intrinsics. RADV la traduit en v_dot2_f32_f16 (Mesa 26.3.1, vtn_alu.c puis
// aco_select_nir_alu.cpp).
spirv_instruction(extensions = ["SPV_VALVE_mixed_float_dot_product"], capabilities = [6912], id = 6916)
float fdot2_mix(f16vec2 a, f16vec2 b, float acc);
#endif
#endif

layout(local_size_x_id = 31) in;

#include "net_conv_consts.glsl"

// L'entrée de la Conv telle que la lit l'INT8 (ConvAttrs::in_quant) ; la porte relit x brut.
float quant_in(float v) {
  return net_quant(v, IN_Q);
}

const uint CING = CIN / GROUPS;
const uint COUTG = COUT / GROUPS;
const uint BLOCKS = (COUTG + 4u * QUADS - 1u) / (4u * QUADS);

KIRARI_NET_BUFFER(0, src, readonly)
#ifdef KIRARI_NET_F16
layout(std430, binding = 0) readonly buffer SourceV { uvec4 v[]; } src_v;
const bool VEC = TX == 1u && LX == 1u && GROUPS == 1u;
#endif
#ifdef KIRARI_CONV_PACKED
// Canaux d'entrée sommés en float16 entre deux vidages vers le float (essai KIRARI_AB_VK_F16P_FLUSH,
// Target::f16p_flush : 16, 32 ou 64). 0 : le vidage d'avant l'essai, à chaque uvec4 lu dans le chemin VEC
// (8 canaux), tous les 16 ailleurs. Chaque vidage coûte une conversion, un plafond et une addition par somme : 43 % des instructions de
// la boucle sur RDNA 2 à 8 canaux (ACO, navi24).
layout(constant_id = 38) const uint FLUSH = 0;
const uint VEC_FLUSH = FLUSH == 0u ? 1u : FLUSH / 8u;  // uvec4 lus entre deux vidages
const uint SCALAR_FLUSH = FLUSH == 0u ? 16u : FLUSH;
layout(std430, binding = 1) readonly buffer Weights { f16vec4 w[]; } weights;
const uint CINGW = CING;  // canaux d'entrée d'une prise de poids
vec4 weight4(uint row, uint ci, uint q) {
  return vec4(weights.w[row + ci * QUADS + q]);
}
#elif defined(KIRARI_CONV_DOT2)
// Poids en float16 rangés par paires de canaux au chargement (conv_weights_pairs), cin d'un groupe complété à
// un nombre pair par un canal nul : pour ci pair, les uvec2 row + ci × QUADS + 2q et 2q + 1 portent les 4
// sorties du quad q, le canal pair en moitié basse de chaque mot, l'impair en haute. Réarrangés dans le noyau,
// des poids uniformes coûtaient autant d'instructions scalaires que de produits ; un dernier canal à part, un
// branchement et une attente de lecture par quad (ACO, navi21).
layout(std430, binding = 1) readonly buffer Weights { uvec2 w[]; } weights;
const uint CINGW = (CING + 1u) & ~1u;
// Les paires (ci, ci + 1) du quad q, ci pair, lues telles quelles.
uvec4 weight_pairs(uint row, uint ci, uint q) {
  const uint i = row + ci * QUADS + 2u * q;
  return uvec4(weights.w[i], weights.w[i + 1u]);
}
// Les 4 sorties du canal ci seul.
vec4 weight4(uint row, uint ci, uint q) {
  const uvec4 w = weight_pairs(row, ci & ~1u, q) >> ((ci & 1u) * 16u);
  return vec4(unpackHalf2x16(w.x).x, unpackHalf2x16(w.y).x, unpackHalf2x16(w.z).x, unpackHalf2x16(w.w).x);
}
// a · w (paires float16) ajoutés aux sommes des 4 sorties.
vec4 dot2_quad(f16vec2 a, uvec4 w, vec4 acc) {
  return vec4(fdot2_mix(a, unpackFloat2x16(w.x), acc.x), fdot2_mix(a, unpackFloat2x16(w.y), acc.y),
              fdot2_mix(a, unpackFloat2x16(w.z), acc.z), fdot2_mix(a, unpackFloat2x16(w.w), acc.w));
}
#else
layout(std430, binding = 1) readonly buffer Weights { vec4 w[]; } weights;
const uint CINGW = CING;
vec4 weight4(uint row, uint ci, uint q) {
  return weights.w[row + ci * QUADS + q];
}
#endif
layout(std430, binding = 2) readonly buffer Bias { float v[]; } bias;
layout(std430, binding = 3) readonly buffer Slope { float v[]; } slope;
KIRARI_NET_BUFFER(4, res, readonly)
KIRARI_NET_BUFFER(5, dst, writeonly)
layout(std430, binding = 6) writeonly buffer Partial { float v[]; } partial;
#ifdef KIRARI_NET_F16
layout(std430, binding = 5) writeonly buffer DestinationQ { f16vec4 v[]; } dst_q;  // quatre float16
// Sortie float16 en Nhwc16, sans DepthToSpace fondu, groupe unique ni découpe de K : les canaux d'un quad sont
// contigus et alignés sur 8 octets (CYP multiple de 16, vues de canaux à des décalages multiples de 16).
const bool WIDE = TY == 1u && LY == 1u && SPACE <= 1u && GROUPS == 1u && SPLIT == 1u;
#endif
#ifdef KIRARI_CONV_PACKED
layout(std430, binding = 5) writeonly buffer DestinationO { uvec4 v[]; } dst_o;  // huit float16

// Deux quads en float16 (to_half4) rangés bit à bit dans un uvec4 : une écriture de 16 octets.
uvec4 half8_bits(vec4 a, vec4 b) {
  const f16vec4 x = to_half4(a);
  const f16vec4 y = to_half4(b);
  return uvec4(packFloat2x16(x.xy), packFloat2x16(x.zw), packFloat2x16(y.xy), packFloat2x16(y.zw));
}
#endif

// L'épilogue d'une somme du canal co : biais, arrondi du résultat, résiduel, activation, porte de SPAN.
float finish(float a, uint n, uint co, uint oy, uint ox) {
  const TDesc xd = TDesc(N, CIN, HIN, WIN, LX, CXP);
  const TDesc rd = TDesc(N, COUT, HOUT, WOUT, LR, CRP);
  float v = a + bias.v[co];
  v = net_quant(v, OUT_Q);
  if (RESIDUAL == 1u) v += KIRARI_LOAD(res, TR, t_index(rd, n, co, oy, ox));
  v = net_activate(ACT, v, ALPHA, LO, HI, ACT == kActPrelu ? slope.v[co] : 0.0);
  // Porte de SPAN : sortie de la forme de x, lue au même élément.
  if (RESIDUAL == 2u) v *= KIRARI_LOAD(src, TX, t_index(xd, n, co, oy, ox)) + KIRARI_LOAD(res, TR, t_index(rd, n, co, oy, ox));
  return v;
}

vec4 finish4(vec4 a, uint n, uint c4, uint oy, uint ox) {
  return vec4(finish(a.x, n, c4, oy, ox), finish(a.y, n, c4 + 1u, oy, ox), finish(a.z, n, c4 + 2u, oy, ox),
              finish(a.w, n, c4 + 3u, oy, ox));
}

#ifdef KIRARI_CONV_TILED
// Variante par tuiles (KIRARI_CONV_TILED, sans groupes, entrée float16 en Nhwc16) : le groupe de travail
// calcule TM pixels de sortie à la suite (toutes lignes confondues, pour les petites grilles) pour 4 × QUADS
// canaux ; chaque invocation, TPG paquets de 4 pixels de PIX quads. K (taps × canaux) avance par paquets de KC
// canaux d'un tap, rangés en mémoire partagée : x en [k][4 pixels], les poids en [k][quad] ; TPG lectures de 8
// octets et PIX de 16 pour 16 × TPG × PIX produits. Les tranches de K (SPLIT) se partagent les paquets.
// La mémoire partagée sert 128 octets par cycle et par SM (Ada) ou par CU (RDNA), pour 128 ou 64 produits : à
// un paquet et un quad, x en float, la boucle en lisait 2 par produit (64 ds_read_b64 pour 256 v_fmac_f32
// sur RDNA 2) ; plus de paquets et de quads par invocation en lisent moins (net/lower_conv.cpp).
layout(constant_id = 39) const uint TPG = 1;      // 38 : FLUSH du direct empaqueté, absent ici
const uint KC = 16u;
const uint QCOLS = QUADS / PIX;                   // invocations côte à côte sur les canaux
const uint PROWS = gl_WorkGroupSize.x / QCOLS;    // invocations côte à côte sur les pixels
const uint PGROUPS = PROWS * TPG;                 // paquets de 4 pixels
const uint TM = PGROUPS * 4u;
// x en float16 tel qu'il est lu, les 4 pixels d'un canal en deux mots, converti au produit (exact) : la
// moitié des octets d'un vec4. ACO en fait des v_fma_mix_f32, sans conversion à part (Mesa 26.3.1, navi21).
#ifdef KIRARI_CONV_DOT2
// Variante à produits par paires (KIRARI_CONV_DOT2, Target::f16_dot2) : x en paires de canaux d'un pixel, telles
// que Nhwc16 les range, [k / 2][4 pixels] ; les poids en float16 par paires de canaux, [k / 2][quad]. Une paire
// par instruction au lieu d'un produit : la moitié des instructions de calcul ; poids en float16, la moitié des
// octets lus et rangés.
shared uvec4 tile_a2[(KC / 2u) * PGROUPS];
shared uvec4 tile_b2[(KC / 2u) * QUADS];
#else
shared uvec2 tile_a[KC * PGROUPS];
shared vec4 tile_b[KC * QUADS];
#endif

void store_quad(vec4 a, uint n, uint split, uint c4, uint oy, uint ox) {
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
#ifdef KIRARI_NET_F16
  if (WIDE && c4 + 3u < COUTG) {
    dst_q.v[t_index(yd, n, c4, oy, ox) / 4u] = to_half4(finish4(a, n, c4, oy, ox));
    return;
  }
#endif
  for (uint k = 0u; k < 4u; ++k) {
    uint co = c4 + k;
    if (co >= COUTG) continue;
    if (SPLIT > 1u) {
      partial.v[(((split * N + n) * COUT + co) * HOUT + oy) * WOUT + ox] = a[k];
      continue;
    }
    KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, oy, ox), finish(a[k], n, co, oy, ox))
  }
}

void main() {
  const uint t = gl_LocalInvocationIndex;
  const uint tq = t % QCOLS;
  const uint tp = t / QCOLS;
  const uint pixels = HOUT * WOUT;
  const uint m0 = gl_WorkGroupID.x * TM;
  const uint split = gl_WorkGroupID.z % SPLIT;
  const uint zb = gl_WorkGroupID.z / SPLIT;
  const uint n = zb / BLOCKS;
  const uint block = zb % BLOCKS;
  const uint chunks = (CING + KC - 1u) / KC;
  const uint steps = KH * KW * chunks;
  const uint per = (steps + SPLIT - 1u) / SPLIT;
  const uint s_lo = min(steps, split * per);
  const uint s_hi = min(steps, s_lo + per);
  // acc[(g × PIX + r) × 4 + p] : pixel p du paquet tp + g × PROWS, quad tq + r × QCOLS (paquets et quads d'une
  // invocation espacés : lectures sans conflit).
  vec4 acc[4u * PIX * TPG];
  [[unroll]] for (uint a = 0u; a < 4u * PIX * TPG; ++a) acc[a] = vec4(0.0);
  for (uint s = s_lo; s < s_hi; ++s) {
    const uint tap = s / chunks;
    const uint c0 = (s % chunks) * KC;
    const uint ky = tap / KW;
    const uint kx = tap % KW;
    // x : PGROUPS paquets de 4 pixels × deux paquets de huit canaux, chacun écrit en 8 uvec2 [k][paquet] ; hors
    // de l'image, au-delà de cin ou des pixels, 0.
    for (uint i = t; i < PGROUPS * 2u; i += gl_WorkGroupSize.x) {
      const uint g = i >> 1u;
      const uint h = i & 1u;
      const uint c = c0 + h * 8u;
      // Les 4 pixels d'un paquet (m0 et g × 4 multiples de 4) tiennent sur une ligne quand WOUT est multiple de
      // 4 : une division au lieu de quatre. Coordonnées non signées : une négative devient grande, une seule
      // comparaison par axe.
      const uint mg = m0 + g * 4u;
      const uint oyg = mg / WOUT;
      const uint oxg = mg % WOUT;
      uvec4 v[4];
      [[unroll]] for (uint j = 0u; j < 4u; ++j) {
        const uint m = mg + j;
        const uint oy = WOUT % 4u == 0u ? oyg : m / WOUT;
        const uint ox = WOUT % 4u == 0u ? oxg + j : m % WOUT;
        const uint iy = oy * SH + ky * DH - PT;
        const uint ix = ox * SW + kx * DW - PL;
        const bool inside = m < pixels && c < CING && iy < HIN && ix < WIN;
        const uint at = inside ? (((n * HIN + iy) * WIN + ix) * CXP + c) / 8u : 0u;
        const uvec4 x = src_v.v[at];  // lecture non gardée, comme celles du noyau direct
        v[j] = inside ? x : uvec4(0u);
      }
#ifdef KIRARI_CONV_DOT2
      [[unroll]] for (uint k2 = 0u; k2 < 4u; ++k2) {
        const uint cc = c + 2u * k2;
        // Canal pair en moitié basse, impair en haute ; canaux de bourrage (au-delà de cin) : 0.
        const uint keep = cc + 1u < CING ? 0xFFFFFFFFu : cc < CING ? 0xFFFFu : 0u;
        tile_a2[(h * 4u + k2) * PGROUPS + g] = uvec4(v[0][k2], v[1][k2], v[2][k2], v[3][k2]) & keep;
      }
#else
      [[unroll]] for (uint k2 = 0u; k2 < 4u; ++k2) {
        const uint k = h * 8u + 2u * k2;
        // Moitié basse : canal pair, haute : impair ; canaux de bourrage (au-delà de cin) : 0.
        const uvec2 lo = uvec2((v[0][k2] & 0xFFFFu) | (v[1][k2] << 16u), (v[2][k2] & 0xFFFFu) | (v[3][k2] << 16u));
        const uvec2 hi =
            uvec2((v[0][k2] >> 16u) | (v[1][k2] & 0xFFFF0000u), (v[2][k2] >> 16u) | (v[3][k2] & 0xFFFF0000u));
        tile_a[k * PGROUPS + g] = c + 2u * k2 < CING ? lo : uvec2(0u);
        tile_a[(k + 1u) * PGROUPS + g] = c + 2u * k2 + 1u < CING ? hi : uvec2(0u);
      }
#endif
    }
    const uint row = ((block * KH + ky) * KW + kx) * CINGW * QUADS;
#ifdef KIRARI_CONV_DOT2
    // Sortie j : le canal pair en moitié basse, l'impair en haute.
    for (uint i = t; i < (KC / 2u) * QUADS; i += gl_WorkGroupSize.x) {
      const uint ci = c0 + 2u * (i / QUADS);
      const uint q = i % QUADS;
      const uvec4 w = weight_pairs(row, min(ci, CINGW - 2u), q);  // lecture non gardée, écartée au-delà de cin
      tile_b2[i] = ci < CING ? w : uvec4(0u);
    }
#else
    for (uint i = t; i < KC * QUADS; i += gl_WorkGroupSize.x) {
      const uint ci = c0 + i / QUADS;
      const vec4 w = weight4(row, min(ci, CING - 1u), i % QUADS);  // lecture non gardée, écartée au-delà de cin
      tile_b[i] = ci < CING ? w : vec4(0.0);
    }
#endif
    barrier();
#ifdef KIRARI_CONV_DOT2
    [[unroll]] for (uint k2 = 0u; k2 < KC / 2u; ++k2) {
      [[unroll]] for (uint g = 0u; g < TPG; ++g) {
        const uvec4 a = tile_a2[k2 * PGROUPS + tp + g * PROWS];
        [[unroll]] for (uint r = 0u; r < PIX; ++r) {
          const uvec4 w = tile_b2[k2 * QUADS + tq + r * QCOLS];
          const uint o = (g * PIX + r) * 4u;
          [[unroll]] for (uint p = 0u; p < 4u; ++p) acc[o + p] = dot2_quad(unpackFloat2x16(a[p]), w, acc[o + p]);
        }
      }
    }
#else
    [[unroll]] for (uint k = 0u; k < KC; ++k) {
      [[unroll]] for (uint g = 0u; g < TPG; ++g) {
        const uvec2 ah = tile_a[k * PGROUPS + tp + g * PROWS];
        const vec4 a = vec4(unpackHalf2x16(ah.x), unpackHalf2x16(ah.y));
        [[unroll]] for (uint r = 0u; r < PIX; ++r) {
          const vec4 w = tile_b[k * QUADS + tq + r * QCOLS];
          const uint o = (g * PIX + r) * 4u;
          acc[o] += a.x * w;
          acc[o + 1u] += a.y * w;
          acc[o + 2u] += a.z * w;
          acc[o + 3u] += a.w * w;
        }
      }
    }
#endif
    barrier();
  }
  [[unroll]] for (uint g = 0u; g < TPG; ++g) {
    [[unroll]] for (uint r = 0u; r < PIX; ++r) {
      const uint c4 = block * 4u * QUADS + 4u * (tq + r * QCOLS);
      [[unroll]] for (uint p = 0u; p < 4u; ++p) {
        const uint m = m0 + (tp + g * PROWS) * 4u + p;
        if (m < pixels) store_quad(acc[(g * PIX + r) * 4u + p], n, split, c4, m / WOUT, m % WOUT);
      }
    }
  }
}
#elif defined(KIRARI_CONV_DW)
// Variante par canal (KIRARI_CONV_DW, Conv en profondeur : un canal d'entrée par canal de sortie, entrée
// float16 en Nhwc16) : chaque invocation calcule un quad de canaux d'un pixel, les invocations voisines les
// quads voisins du même pixel, d'où des lectures de 8 octets contiguës ; le noyau direct, un canal par groupe
// de travail, n'en gardait qu'un sur quatre et lisait 2 octets par pixel. Poids rangés comme ceux du direct à
// un quad ([canal][kh][kw][4], seule la première valeur porte).
layout(std430, binding = 0) readonly buffer SourceD { uvec2 v[]; } src_d;
const uint QN = (COUT + 3u) / 4u;

void main() {
  const uint i = gl_GlobalInvocationID.x;
  const uint n = gl_WorkGroupID.z;
  if (i >= HOUT * WOUT * QN) return;
  const uint c4 = (i % QN) * 4u;
  const uint pix = i / QN;
  const uint oy = pix / WOUT;
  const uint ox = pix % WOUT;
  vec4 acc = vec4(0.0);
  // Lectures non gardées, écartées hors de l'image ou au-delà de cout (comme le noyau direct, plus bas) : ni
  // région d'exécution ni attente par prise.
  for (uint ky = 0u; ky < KH; ++ky) {
    const int iy = int(oy * SH + ky * DH) - int(PT);
    const bool row_in = iy >= 0 && iy < int(HIN);
    for (uint kx = 0u; kx < KW; ++kx) {
      const int ix = int(ox * SW + kx * DW) - int(PL);
      const bool tap_in = row_in && ix >= 0 && ix < int(WIN);
      const uvec2 raw = src_d.v[tap_in ? (((n * HIN + uint(iy)) * WIN + uint(ix)) * CXP + c4) / 4u : 0u];
      const vec4 xv = tap_in ? vec4(unpackHalf2x16(raw.x), unpackHalf2x16(raw.y)) : vec4(0.0);
      const uint tap = ky * KW + kx;
      vec4 wv;
      for (uint k = 0u; k < 4u; ++k) {
        const float w = float(weights.w[min(c4 + k, COUT - 1u) * KH * KW + tap].x);
        wv[k] = c4 + k < COUT ? w : 0.0;
      }
      acc += xv * wv;
    }
  }
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  if (TY == 1u && LY == 1u && SPACE <= 1u && c4 + 3u < COUT) {
    dst_q.v[t_index(yd, n, c4, oy, ox) / 4u] = to_half4(finish4(acc, n, c4, oy, ox));
    return;
  }
  for (uint k = 0u; k < 4u; ++k) {
    const uint co = c4 + k;
    if (co < COUT)
      KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, oy, ox), finish(acc[k], n, co, oy, ox))
  }
}
#else
void main() {
  const TDesc xd = TDesc(N, CIN, HIN, WIN, LX, CXP);
  // La sortie stockée : celle du DepthToSpace fondu quand SPACE > 1.
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  uint ox0 = gl_GlobalInvocationID.x * PIX;
  uint oy = gl_WorkGroupID.y;
  // z : (n, groupe, bloc de canaux, tranche de K), la tranche la plus rapide.
  uint split = gl_WorkGroupID.z % SPLIT;
  uint zb = gl_WorkGroupID.z / SPLIT;
  uint n = zb / (GROUPS * BLOCKS);
  uint gb = zb % (GROUPS * BLOCKS);
  // Les canaux d'entrée de la tranche, par multiples de 8 (lectures uvec4 du chemin VEC).
  const uint chunk = ((CING + SPLIT - 1u) / SPLIT + 7u) / 8u * 8u;
  uint c_lo = min(CING, split * chunk);
  uint c_hi = min(CING, c_lo + chunk);
  if (ox0 >= WOUT) return;
  uint g = gb / BLOCKS;
  uint first_out = (gb % BLOCKS) * 4u * QUADS;

  // acc[p * QUADS + q] : pixel ox0 + p, canaux first_out + 4q à 4q + 3.
  vec4 acc[PIX * QUADS];
  for (uint a = 0u; a < PIX * QUADS; ++a) acc[a] = vec4(0.0);
  for (uint ky = 0u; ky < KH; ++ky) {
    int iy = int(oy * SH + ky * DH) - int(PT);
    if (iy < 0 || iy >= int(HIN)) continue;
    for (uint kx = 0u; kx < KW; ++kx) {
      // Colonne d'entrée de chaque pixel ; hors de l'image (ou pixel au-delà de la ligne), rien. Les lectures
      // ne sont pas gardées : hors de l'image, l'élément 0 est lu puis écarté. Gardée, chaque lecture devient sous
      // ACO une région d'exécution suivie de son attente ; sans garde, le compilateur les regroupe et déroule
      // (paires Nchw, navi21 : 209 instructions par paire au lieu de 109).
      int ix[PIX];
      bool inside[PIX];
      bool any = false;
      for (uint p = 0u; p < PIX; ++p) {
        ix[p] = int((ox0 + p) * SW + kx * DW) - int(PL);
        inside[p] = ix[p] >= 0 && ix[p] < int(WIN) && ox0 + p < WOUT;
        any = any || inside[p];
      }
      if (!any) continue;
      uint row = ((gb * KH + ky) * KW + kx) * CINGW * QUADS;
#ifdef KIRARI_NET_F16
      if (VEC) {
        // Huit canaux par uvec4 ; les canaux de bourrage (au-delà de cin) ne sont pas lus.
        uint base[PIX];
        for (uint p = 0u; p < PIX; ++p)
          base[p] = inside[p] ? (((n * HIN + uint(iy)) * WIN + uint(ix[p])) * CXP) / 8u : 0u;
        uint full = CING / 8u;
        uint c8_hi = min(full, c_hi / 8u);
#ifdef KIRARI_CONV_PACKED
        // Vidage tous les VEC_FLUSH uvec4 et au dernier : la condition se plie à la spécialisation une fois la
        // boucle déroulée (sans [[unroll]], ACO la garde en boucle dès que le vidage n'est plus à chaque tour).
        const uint c8_lo = c_lo / 8u;
        f16vec4 part[PIX * QUADS];
        for (uint a = 0u; a < PIX * QUADS; ++a) part[a] = f16vec4(0.0);
        [[unroll]] for (uint c8 = c8_lo; c8 < c8_hi; ++c8) {
          uvec4 packed[PIX];
          for (uint p = 0u; p < PIX; ++p) {
            const uvec4 v = src_v.v[base[p] + c8];
            packed[p] = inside[p] ? v : uvec4(0u);
          }
          for (uint h = 0u; h < 4u; ++h) {
            uint ci = c8 * 8u + 2u * h;
            for (uint q = 0u; q < QUADS; ++q) {
              f16vec4 w0 = weights.w[row + ci * QUADS + q];
              f16vec4 w1 = weights.w[row + (ci + 1u) * QUADS + q];
              for (uint p = 0u; p < PIX; ++p) {
                f16vec2 xv = unpackFloat2x16(packed[p][h]);
                if (IN_Q != 0.0) xv = f16vec2(quant_in(float(xv.x)), quant_in(float(xv.y)));  // comme la queue (B49-05)
                part[p * QUADS + q] += xv.x * w0;
                part[p * QUADS + q] += xv.y * w1;
              }
            }
          }
          if ((c8 + 1u - c8_lo) % VEC_FLUSH == 0u || c8 + 1u == c8_hi) {
            for (uint a = 0u; a < PIX * QUADS; ++a) {
              acc[a] += clamp(vec4(part[a]), vec4(-60000.0), vec4(60000.0));
              part[a] = f16vec4(0.0);
            }
          }
        }
#elif defined(KIRARI_CONV_DOT2)
        // Produits par paires (Target::f16_dot2) : x tel que Nhwc16 le range, une paire de canaux par mot, face aux
        // poids rangés de même. Jamais sur une Conv quantifiée (IN_Q, lower_conv.cpp).
        for (uint c8 = c_lo / 8u; c8 < c8_hi; ++c8) {
          uvec4 packed[PIX];
          for (uint p = 0u; p < PIX; ++p) {
            const uvec4 v = src_v.v[base[p] + c8];
            packed[p] = inside[p] ? v : uvec4(0u);
          }
          for (uint h = 0u; h < 4u; ++h) {
            uint ci = c8 * 8u + 2u * h;
            for (uint q = 0u; q < QUADS; ++q) {
              const uvec4 wp = weight_pairs(row, ci, q);
              for (uint p = 0u; p < PIX; ++p)
                acc[p * QUADS + q] = dot2_quad(unpackFloat2x16(packed[p][h]), wp, acc[p * QUADS + q]);
            }
          }
        }
#else
        for (uint c8 = c_lo / 8u; c8 < c8_hi; ++c8) {
          uvec4 packed[PIX];
          for (uint p = 0u; p < PIX; ++p) {
            const uvec4 v = src_v.v[base[p] + c8];
            packed[p] = inside[p] ? v : uvec4(0u);
          }
          for (uint h = 0u; h < 4u; ++h) {
            uint ci = c8 * 8u + 2u * h;
            for (uint q = 0u; q < QUADS; ++q) {
              vec4 w0 = weights.w[row + ci * QUADS + q];
              vec4 w1 = weights.w[row + (ci + 1u) * QUADS + q];
              for (uint p = 0u; p < PIX; ++p) {
                vec2 xv = unpackHalf2x16(packed[p][h]);
                if (IN_Q != 0.0) xv = vec2(quant_in(xv.x), quant_in(xv.y));
                acc[p * QUADS + q] += xv.x * w0;
                acc[p * QUADS + q] += xv.y * w1;
              }
            }
          }
        }
#endif
        for (uint ci = max(full * 8u, c_lo); ci < c_hi; ++ci) {
          float xv[PIX];
          for (uint p = 0u; p < PIX; ++p) {
            const uint at = inside[p] ? t_index(xd, n, ci, uint(iy), uint(ix[p])) : 0u;
            const float v = quant_in(KIRARI_LOAD(src, TX, at));
            xv[p] = inside[p] ? v : 0.0;
          }
          for (uint q = 0u; q < QUADS; ++q) {
            vec4 wv = weight4(row, ci, q);
            for (uint p = 0u; p < PIX; ++p) acc[p * QUADS + q] += xv[p] * wv;
          }
        }
        continue;
      }
#endif
#ifdef KIRARI_CONV_PACKED
      for (uint c0 = c_lo; c0 < c_hi; c0 += SCALAR_FLUSH) {
        f16vec4 part[PIX * QUADS];
        for (uint a = 0u; a < PIX * QUADS; ++a) part[a] = f16vec4(0.0);
        uint c1 = min(c0 + SCALAR_FLUSH, c_hi);
        for (uint ci = c0; ci < c1; ++ci) {
          float16_t xv[PIX];
          for (uint p = 0u; p < PIX; ++p) {
            const uint at = inside[p] ? t_index(xd, n, g * CING + ci, uint(iy), uint(ix[p])) : 0u;
            const float16_t v = float16_t(quant_in(KIRARI_LOAD(src, TX, at)));
            xv[p] = inside[p] ? v : float16_t(0.0);
          }
          for (uint q = 0u; q < QUADS; ++q) {
            f16vec4 wv = weights.w[row + ci * QUADS + q];
            for (uint p = 0u; p < PIX; ++p) part[p * QUADS + q] += xv[p] * wv;
          }
        }
        for (uint a = 0u; a < PIX * QUADS; ++a) acc[a] += clamp(vec4(part[a]), vec4(-60000.0), vec4(60000.0));
      }
#else
#ifdef KIRARI_CONV_DOT2
      // Hors du chemin VEC (x en Nchw, groupes) : les deux canaux d'une paire lus chacun dans son plan, face aux
      // poids rangés de même ; c_lo est pair (multiple de 8), un dernier canal seul (cin impair) a pour voisin 0.
      // Une seule boucle : suivie d'une queue canal par canal, lavapipe (LLVM 20) plantait à l'exécution.
      for (uint ci = c_lo; ci < c_hi; ci += 2u) {
        const bool pair = ci + 1u < c_hi;
        uint xv[PIX];
        for (uint p = 0u; p < PIX; ++p) {
          const uint at = inside[p] ? t_index(xd, n, g * CING + ci, uint(iy), uint(ix[p])) : 0u;
          const uint next = inside[p] && pair ? t_index(xd, n, g * CING + ci + 1u, uint(iy), uint(ix[p])) : 0u;
          const vec2 v = vec2(KIRARI_LOAD(src, TX, at), pair ? KIRARI_LOAD(src, TX, next) : 0.0);
          xv[p] = inside[p] ? packHalf2x16(v) : 0u;  // exact : x en float16 (lower_conv.cpp)
        }
        for (uint q = 0u; q < QUADS; ++q) {
          const uvec4 wp = weight_pairs(row, ci, q);
          for (uint p = 0u; p < PIX; ++p)
            acc[p * QUADS + q] = dot2_quad(unpackFloat2x16(xv[p]), wp, acc[p * QUADS + q]);
        }
      }
#else
      for (uint ci = c_lo; ci < c_hi; ++ci) {
        float xv[PIX];
        for (uint p = 0u; p < PIX; ++p) {
          const uint at = inside[p] ? t_index(xd, n, g * CING + ci, uint(iy), uint(ix[p])) : 0u;
          const float v = quant_in(KIRARI_LOAD(src, TX, at));
          xv[p] = inside[p] ? v : 0.0;
        }
        for (uint q = 0u; q < QUADS; ++q) {
          vec4 wv = weight4(row, ci, q);
          for (uint p = 0u; p < PIX; ++p) acc[p * QUADS + q] += xv[p] * wv;
        }
      }
#endif
#endif
    }
  }

  for (uint p = 0u; p < PIX; ++p) {
    uint ox = ox0 + p;
    if (ox >= WOUT) break;
    for (uint q = 0u; q < QUADS; ++q) {
      const uint c4 = first_out + 4u * q;
#ifdef KIRARI_NET_F16
      // Un quad entier : une écriture de 8 octets ; deux quads voisins en fp16 empaqueté : une de 16.
      if (WIDE && c4 + 3u < COUTG) {
        const uint at = t_index(yd, n, c4, oy, ox);
        const vec4 o4 = finish4(acc[p * QUADS + q], n, c4, oy, ox);
#ifdef KIRARI_CONV_PACKED
        if (QUADS % 2u == 0u && q % 2u == 0u && c4 + 7u < COUTG) {
          dst_o.v[at / 8u] = half8_bits(o4, finish4(acc[p * QUADS + q + 1u], n, c4 + 4u, oy, ox));
          ++q;
          continue;
        }
#endif
        dst_q.v[at / 4u] = to_half4(o4);
        continue;
      }
#endif
      for (uint k = 0u; k < 4u; ++k) {
        uint o = c4 + k;
        if (o >= COUTG) continue;
        uint co = g * COUTG + o;
        if (SPLIT > 1u) {
          // Somme partielle brute : l'épilogue attend la somme des tranches (net_conv_reduce).
          partial.v[(((split * N + n) * COUT + co) * HOUT + oy) * WOUT + ox] = acc[p * QUADS + q][k];
          continue;
        }
        KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, oy, ox), finish(acc[p * QUADS + q][k], n, co, oy, ox))
      }
    }
  }
}
#endif
