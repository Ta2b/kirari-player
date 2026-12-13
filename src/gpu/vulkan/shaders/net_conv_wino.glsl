// Conv 3 × 3 de pas 1 par Winograd F(2×2, 3×3) (Lavin et Gray, 2015), pour les GPU sans unités
// matricielles (Arc intégré des Core Ultra, Radeon RDNA2, UHD) : 16 produits par tuile de 2 × 2
// pixels et par paire (cin, cout) au lieu de 36, soit 2,25 fois moins. Chaque invocation calcule
// une tuile de sortie pour QUADS × 4 canaux : la tuile d'entrée 4 × 4 de deux canaux à la fois
// (un uint, deux float16 ; huit canaux par uvec4 à un quad et cin multiple de 8), V = Bᵀ d B, puis
// M += U ⊙ V avec U = G g Gᵀ calculé par l'hôte (net/weights.cpp, winograd_weights, rangé [bloc][cin][position][quad] en vec4, lu à l'identique
// par tout le groupe de travail), enfin Y = Aᵀ M A et l'épilogue de net_conv.glsl (biais,
// résiduel ou porte de SPAN, activation, DepthToSpace fondu). Entrée float16 en Nhwc16, groupe
// unique ; les canaux de bourrage ne sont pas lus. L'autotuner compare sa sortie au noyau direct.
// Variante KIRARI_CONV_PACKED (fp16 de calcul, comme net_conv_f16p) : U en float16, V et les produits
// en f16vec, sommés par paquets de 16 canaux puis ajoutés à M en float.
// Variante KIRARI_CONV_DOT2 (Target::f16_dot2, net_dot2.glsl) : V en f16vec2 comme l'empaquetée (deux canaux
// par instruction), U en float16 rangé par paires de canaux (winograd_weights_pairs), M += U · V en produits
// par paires à somme float : la moitié des instructions de la transformée et des produits.
// WT > 1 (variante winograd_tiles) : WT tuiles voisines sur la ligne par invocation, comme le blocage en
// registres des noyaux CUDA (Rows lignes par warp) : chaque poids lu sert WT fois au lieu d'une, et les
// colonnes communes à deux tuiles ne se lisent qu'une fois. Chaque tuile somme dans le même ordre qu'à WT 1.
#include "net_tensor.glsl"
#include "net_activation.glsl"
#extension GL_EXT_control_flow_attributes : require
#ifdef KIRARI_CONV_DOT2
#include "net_dot2.glsl"
#endif
#if defined(KIRARI_CONV_PACKED) || defined(KIRARI_CONV_DOT2)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define WINO_D f16vec2
#define WINO_UNPACK unpackFloat2x16
#define WINO_SCALAR float16_t
#else
#define WINO_D vec2
#define WINO_UNPACK unpackHalf2x16
#define WINO_SCALAR float
#endif

layout(local_size_x_id = 31) in;

layout(constant_id = 0) const uint TX = 1;
layout(constant_id = 1) const uint TY = 0;
layout(constant_id = 2) const uint TR = 0;
layout(constant_id = 3) const uint LX = 1;
layout(constant_id = 4) const uint LY = 0;
layout(constant_id = 5) const uint LR = 0;
layout(constant_id = 6) const uint CXP = 16;
layout(constant_id = 7) const uint CYP = 16;
layout(constant_id = 8) const uint CRP = 16;
layout(constant_id = 9) const uint N = 1;
layout(constant_id = 10) const uint CIN = 1;
layout(constant_id = 11) const uint HIN = 1;
layout(constant_id = 12) const uint WIN = 1;
layout(constant_id = 13) const uint COUT = 1;
layout(constant_id = 14) const uint HOUT = 1;
layout(constant_id = 15) const uint WOUT = 1;
// 16 à 21 (noyau, pas, dilatation) : 3 × 3, pas 1, sans dilatation, vérifiés par l'hôte.
layout(constant_id = 22) const uint PT = 1;
layout(constant_id = 23) const uint PL = 1;
layout(constant_id = 25) const uint ACT = 0;
layout(constant_id = 26) const float ALPHA = 0.0;
layout(constant_id = 27) const float LO = 0.0;
layout(constant_id = 28) const float HI = 0.0;
layout(constant_id = 29) const uint RESIDUAL = 0;
layout(constant_id = 30) const uint QUADS = 1;
// 31 : la taille du groupe de travail ; 32 (PIX de net_conv.glsl) : 1.
layout(constant_id = 33) const uint SPACE = 0;      // DepthToSpace fondu : blocs de SPACE × SPACE
layout(constant_id = 34) const uint SPACE_CRD = 0;  // 1 : ordre CRD, 0 : DCR
// 35 et 36 (IN_Q, OUT_Q de net_conv.glsl) : 0, Winograd ne quantifie pas.
layout(constant_id = 37) const uint WT = 1;  // tuiles de 2 × 2 par invocation, côte à côte sur la ligne

const uint BLOCKS = (COUT + 4u * QUADS - 1u) / (4u * QUADS);
const uint TILES_W = (WOUT + 2u * WT - 1u) / (2u * WT);  // groupes de WT tuiles
const uint TILES_H = (HOUT + 1u) / 2u;
const uint COLS = 2u * WT + 2u;                          // colonnes d'entrée lues

KIRARI_NET_BUFFER(0, src, readonly)
layout(std430, binding = 0) readonly buffer SourceU { uint v[]; } src_u;  // deux float16 par uint
layout(std430, binding = 0) readonly buffer SourceQ { uvec4 v[]; } src_q;  // huit float16
#ifdef KIRARI_CONV_PACKED
layout(std430, binding = 1) readonly buffer Weights { f16vec4 w[]; } weights;
#elif defined(KIRARI_CONV_DOT2)
// [bloc][paire de canaux][position][quad], cin complété à un nombre pair par un canal nul.
layout(std430, binding = 1) readonly buffer Weights { uvec4 w[]; } weights;
#else
layout(std430, binding = 1) readonly buffer Weights { vec4 w[]; } weights;
#endif
layout(std430, binding = 2) readonly buffer Bias { float v[]; } bias;
layout(std430, binding = 3) readonly buffer Slope { float v[]; } slope;
KIRARI_NET_BUFFER(4, res, readonly)
KIRARI_NET_BUFFER(5, dst, writeonly)
layout(std430, binding = 5) writeonly buffer DestinationQ { f16vec4 v[]; } dst_q;  // quatre float16

void main() {
  const TDesc xd = TDesc(N, CIN, HIN, WIN, LX, CXP);
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  const TDesc rd = TDesc(N, COUT, HOUT, WOUT, LR, CRP);
  // Les groupes de tuiles de toutes les lignes à la suite : une ligne étroite (RIFE, 60 pixels, 30 tuiles) ne
  // laisse plus la moitié d'un groupe de 64 invocations sans travail.
  const uint g = gl_GlobalInvocationID.x;
  if (g >= TILES_W * TILES_H) return;
  const uint tx = g % TILES_W;
  const uint oy0 = (g / TILES_W) * 2u;
  const uint n = gl_WorkGroupID.z / BLOCKS;
  const uint blk = gl_WorkGroupID.z % BLOCKS;
  const uint ox0 = tx * 2u * WT;

  // Les 4 lignes et COLS colonnes d'entrée des WT tuiles : premier uint de chaque ligne et de chaque
  // colonne (CXP / 2 uint par pixel), et lesquelles tombent dans l'image ; hors d'elle, des zéros.
  uint row_at[4];
  uint col_at[COLS];
  bool row_in[4];
  bool col_in[COLS];
  [[unroll]] for (uint r = 0u; r < 4u; ++r) {
    const int iy = int(oy0 + r) - int(PT);
    row_in[r] = iy >= 0 && iy < int(HIN);
    row_at[r] = row_in[r] ? (n * HIN + uint(iy)) * WIN * (CXP / 2u) : 0u;
  }
  [[unroll]] for (uint c = 0u; c < COLS; ++c) {
    const int ix = int(ox0 + c) - int(PL);
    col_in[c] = ix >= 0 && ix < int(WIN);
    col_at[c] = col_in[c] ? uint(ix) * (CXP / 2u) : 0u;
  }

  // m[(t × 16 + p) × QUADS + q] : tuile t, position p, quad q.
  vec4 m[16 * QUADS * WT];
  [[unroll]] for (uint a = 0u; a < 16u * QUADS * WT; ++a) m[a] = vec4(0.0);
#ifdef KIRARI_CONV_PACKED
  f16vec4 part[16 * QUADS * WT];
  [[unroll]] for (uint a = 0u; a < 16u * QUADS * WT; ++a) part[a] = f16vec4(0.0);
#endif
  const uint pairs = CIN / 2u;
  // cin multiple de 8, un quad et une tuile : les huit canaux d'un pixel en une lecture uvec4 (16 octets, comme
  // les noyaux CUDA), puis leurs quatre paires dans le même ordre qu'une lecture par paire. Au-delà d'un quad
  // ou d'une tuile, les 4 × COLS uvec4 gardés s'ajoutent à des sommes déjà nombreuses : lavapipe y perd de 30
  // à 60 % (gagne de 7 à 23 % à un quad) ; une lecture par paire, comme avant.
  const uint STEP = CIN % 8u == 0u && QUADS == 1u && WT == 1u ? 4u : 1u;
  for (uint cb = 0u; cb < (STEP == 4u ? pairs : pairs + 1u); cb += STEP) {
    uvec4 e8[4 * COLS];
    if (STEP == 4u) {
      [[unroll]] for (uint r = 0u; r < 4u; ++r) {
        [[unroll]] for (uint c = 0u; c < COLS; ++c)
        {
          // Lecture non gardée (row_at, col_at à 0 hors de l'image), écartée ensuite : comme net_conv.glsl.
          const uvec4 x = src_q.v[(row_at[r] + col_at[c] + cb) / 4u];
          e8[r * COLS + c] = row_in[r] && col_in[c] ? x : uvec4(0u);
        }
      }
    }
    [[unroll]] for (uint h = 0u; h < STEP; ++h) {
      // Deux canaux par uint ; le dernier, seul, quand cin est impair.
      const uint cp = cb + h;
      const bool single = cp == pairs;
      if (single && CIN % 2u == 0u) break;
      const uint ci = cp * 2u;
      WINO_D e[4 * COLS];
      [[unroll]] for (uint r = 0u; r < 4u; ++r) {
        [[unroll]] for (uint c = 0u; c < COLS; ++c) {
          WINO_D v = WINO_D(0.0);
          if (STEP == 4u) {
            v = WINO_UNPACK(e8[r * COLS + c][h]);
          } else if (!single) {
            const WINO_D x = WINO_UNPACK(src_u.v[row_at[r] + col_at[c] + cp]);
            v = row_in[r] && col_in[c] ? x : WINO_D(0.0);
          } else if (row_in[r] && col_in[c]) {
            const uint iy = oy0 + r - PT;
            const uint ix = ox0 + c - PL;
            v.x = WINO_SCALAR(KIRARI_LOAD(src, TX, t_index(xd, n, ci, iy, ix)));
          }
          e[r * COLS + c] = v;
        }
      }
      WINO_D d[16 * WT];
      [[unroll]] for (uint t = 0u; t < WT; ++t) {
        // V = Bᵀ d B : les lignes, puis les colonnes ; Bᵀ = [1 0 -1 0 ; 0 1 1 0 ; 0 -1 1 0 ; 0 1 0 -1].
        [[unroll]] for (uint c = 0u; c < 4u; ++c) {
          const WINO_D d0 = e[c + 2u * t];
          const WINO_D d1 = e[COLS + c + 2u * t];
          const WINO_D d2 = e[2u * COLS + c + 2u * t];
          const WINO_D d3 = e[3u * COLS + c + 2u * t];
          d[t * 16u + c] = d0 - d2;
          d[t * 16u + 4u + c] = d1 + d2;
          d[t * 16u + 8u + c] = d2 - d1;
          d[t * 16u + 12u + c] = d1 - d3;
        }
        [[unroll]] for (uint r = 0u; r < 4u; ++r) {
          const uint b = t * 16u + r * 4u;
          const WINO_D t0 = d[b];
          const WINO_D t1 = d[b + 1u];
          const WINO_D t2 = d[b + 2u];
          const WINO_D t3 = d[b + 3u];
          d[b] = t0 - t2;
          d[b + 1u] = t1 + t2;
          d[b + 2u] = t2 - t1;
          d[b + 3u] = t1 - t3;
        }
      }
#ifdef KIRARI_CONV_DOT2
      // Le canal seul d'un cin impair : v.y nul, et son voisin de poids aussi.
      const uint wp = (blk * ((CIN + 1u) / 2u) + cp) * 16u * QUADS;
      [[unroll]] for (uint p = 0u; p < 16u; ++p) {
        [[unroll]] for (uint q = 0u; q < QUADS; ++q) {
          const uvec4 w = weights.w[wp + p * QUADS + q];
          [[unroll]] for (uint t = 0u; t < WT; ++t)
            m[(t * 16u + p) * QUADS + q] = dot2_quad(d[t * 16u + p], w, m[(t * 16u + p) * QUADS + q]);
        }
      }
#else
      const uint w0 = (blk * CIN + ci) * 16u * QUADS;
#ifdef KIRARI_CONV_PACKED
      [[unroll]] for (uint p = 0u; p < 16u; ++p) {
        [[unroll]] for (uint q = 0u; q < QUADS; ++q) {
          const f16vec4 wx = weights.w[w0 + p * QUADS + q];
          const f16vec4 wy = single ? f16vec4(0.0) : weights.w[w0 + (16u + p) * QUADS + q];
          [[unroll]] for (uint t = 0u; t < WT; ++t) {
            part[(t * 16u + p) * QUADS + q] += d[t * 16u + p].x * wx;
            if (!single) part[(t * 16u + p) * QUADS + q] += d[t * 16u + p].y * wy;
          }
        }
      }
      // Tous les 16 canaux, et au dernier : les sommes float16 passent en float.
      if (cp % 8u == 7u || cp + 1u >= pairs + (CIN % 2u)) {
        [[unroll]] for (uint a = 0u; a < 16u * QUADS * WT; ++a) {
          m[a] += clamp(vec4(part[a]), vec4(-60000.0), vec4(60000.0));  // somme float16 plafonnée (B49-01)
          part[a] = f16vec4(0.0);
        }
      }
#else
      [[unroll]] for (uint p = 0u; p < 16u; ++p) {
        [[unroll]] for (uint q = 0u; q < QUADS; ++q) {
          const vec4 wx = weights.w[w0 + p * QUADS + q];
          const vec4 wy = single ? vec4(0.0) : weights.w[w0 + (16u + p) * QUADS + q];
          [[unroll]] for (uint t = 0u; t < WT; ++t) {
            m[(t * 16u + p) * QUADS + q] += d[t * 16u + p].x * wx;
            if (!single) m[(t * 16u + p) * QUADS + q] += d[t * 16u + p].y * wy;
          }
        }
      }
#endif
#endif
    }
  }

  [[unroll]] for (uint t = 0u; t < WT; ++t) {
    [[unroll]] for (uint q = 0u; q < QUADS; ++q) {
      // Y = Aᵀ M A, Aᵀ = [1 1 1 0 ; 0 1 -1 -1] : les lignes, puis les colonnes.
      vec4 s[8];
      [[unroll]] for (uint c = 0u; c < 4u; ++c) {
        const vec4 m0 = m[(t * 16u + c) * QUADS + q];
        const vec4 m1 = m[(t * 16u + 4u + c) * QUADS + q];
        const vec4 m2 = m[(t * 16u + 8u + c) * QUADS + q];
        const vec4 m3 = m[(t * 16u + 12u + c) * QUADS + q];
        s[c] = m0 + m1 + m2;
        s[4u + c] = m1 - m2 - m3;
      }
      vec4 y[4];
      [[unroll]] for (uint u = 0u; u < 2u; ++u) {
        y[u * 2u] = s[u * 4u] + s[u * 4u + 1u] + s[u * 4u + 2u];
        y[u * 2u + 1u] = s[u * 4u + 1u] - s[u * 4u + 2u] - s[u * 4u + 3u];
      }
      [[unroll]] for (uint u = 0u; u < 2u; ++u) {
        const uint oy = oy0 + u;
        if (oy >= HOUT) break;
        [[unroll]] for (uint w = 0u; w < 2u; ++w) {
          const uint ox = ox0 + 2u * t + w;
          if (ox >= WOUT) break;
          // Quatre canaux float16 contigus en Nhwc16 : une écriture de 8 octets au lieu de quatre de 2 (les
          // lignes de 16 octets des épilogues CUDA), mêmes arrondis que to_half.
          const uint c4 = blk * 4u * QUADS + 4u * q;
          const bool packed_store = TY == 1u && LY == 1u && SPACE <= 1u && c4 + 3u < COUT;
          vec4 o4 = vec4(0.0);
          [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            const uint co = c4 + k;
            if (co >= COUT) continue;
            float v = y[u * 2u + w][k] + bias.v[co];
            if (RESIDUAL == 1u) v += KIRARI_LOAD(res, TR, t_index(rd, n, co, oy, ox));
            v = net_activate(ACT, v, ALPHA, LO, HI, ACT == kActPrelu ? slope.v[co] : 0.0);
            // Porte de SPAN : sortie de la forme de x, lue au même élément.
            if (RESIDUAL == 2u) v *= KIRARI_LOAD(src, TX, t_index(xd, n, co, oy, ox)) + KIRARI_LOAD(res, TR, t_index(rd, n, co, oy, ox));
            if (packed_store) {
              o4[k] = v;
            } else {
              KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, oy, ox), v)
            }
          }
          if (packed_store) dst_q.v[t_index(yd, n, c4, oy, ox) / 4u] = to_half4(o4);
        }
      }
    }
  }
}
