// Conv 2D par matrices coopératives (VK_KHR_cooperative_matrix), en produit implicite : M = les
// pixels de sortie, N = les canaux de sortie arrondis à 16, K = kh × kw × cinp (cinp : canaux
// d'entrée rangés en Nhwc16). Chaque sous-groupe calcule TM tuiles de 16 pixels pour toutes les
// tuiles de 16 canaux ; un groupe de travail de WG invocations en compte WG / SGS. Le produit
// avance par étapes : une prise (ky, kx) et un paquet de KC canaux (KC divise cinp). La matrice A
// de l'étape (KC canaux de BM pixels, nuls hors de l'image et au-delà de cin) est copiée en
// mémoire partagée, en double tampon : la copie de l'étape suivante part avant les produits de
// l'étape courante, une seule barrière par étape. Les lignes de A sont espacées de KC / 8 + 1
// uvec4 dès KC = 32, contre les conflits de bancs. B (KC × Np, poids rangés par net/weights.cpp,
// matrix_weights) est lue dans le tampon, ou copiée elle aussi en mémoire partagée et en double
// tampon (SHARED_B, au choix de l'autotuner). Avec KIRARI_COOPMAT_TILED_B (modules « _tb »), B est
// rangée par tuiles de 16 × 16 contiguës (matrix_weights_tiled) : chaque coopMatLoad de B lit 512
// octets d'un bloc au lieu de 16 lignes de 32 octets au pas Np. Avec B_COLS, chaque tuile est en plus rangée
// en colonnes (matrix_weights_columns) et lue ainsi : sur RDNA 3, où chaque voie d'un WMMA tient une colonne de
// B, ses 16 demis sont contigus et se lisent en deux fois 16 octets au lieu de 16 lectures de 2 octets
// (RADV, ACO). Produits en float16, sommes en float. L'épilogue
// (biais, résiduel, activation, porte de SPAN quand RESIDUAL = 2) passe tuile par tuile par la
// mémoire partagée, puis écrit la sortie dans sa disposition et son type, à sa place après le
// DepthToSpace fondu quand SPACE > 1. Avec DIRECT_EPI (sommes en float seulement), une tuile
// pleine reste en registres : les sommes partent du biais, le résiduel s'y ajoute par un produit
// avec l'identité (rangée après le biais), l'activation se fait élément par élément et la tuile
// float16 s'écrit d'un coopMatStore ; la dernière tuile, incomplète, reprend le chemin par la
// mémoire partagée. Entrée float16 en Nhwc16 exigée (l'hôte ne propose cette variante qu'alors).
// Avec SPLIT > 1 (découpe de K, pour les petites images où la grille ne remplit pas l'appareil), chaque
// groupe ne parcourt qu'une tranche des étapes et écrit ses sommes brutes dans le tampon de travail ;
// net_conv_reduce les ajoute et applique l'épilogue, comme pour la Conv directe découpée.
// Référence : lower/op_window.cpp (eval_conv).
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : require
#include "net_tensor.glsl"
#include "net_activation.glsl"

// Variante « _acc16 » (KIRARI_COOPMAT_ACC16) : sommes en float16, quand le pilote annonce ces
// tuiles ; les GeForce les calculent deux fois plus vite que les sommes en float.
#ifdef KIRARI_COOPMAT_ACC16
#define ACC_T float16_t
#else
#define ACC_T float
#endif

// Variante « _m8 » (KIRARI_COOPMAT_M8) : tuiles de 8 pixels, celles des XMX d'Intel Xe2 (8 × 16 × 16, f16 → f32) :
// A de 8 × 16, sommes de 8 × 16, B de 16 × 16 rangée comme ailleurs. Sommes en float, ni HALO ni DIRECT_EPI : le
// module ne déclare que les types de cette tuile. L'hôte exige des sous-groupes de 16 (net/conv_m8.cpp).
#ifdef KIRARI_COOPMAT_M8
#ifdef KIRARI_COOPMAT_ACC16
#error "KIRARI_COOPMAT_M8 : sommes en float seulement"
#endif
#define KIRARI_TILE_M 8
#else
#define KIRARI_TILE_M 16
#endif

// Modules « _tb » (KIRARI_COOPMAT_TILED_B) : poids rangés par tuiles de 16 × 16 (net/weights.h,
// matrix_weights_tiled). La tuile (k / 16, j) commence à k × NP + j × 256 demis, au même endroit que
// les 16 lignes de K qui la portent dans le rangement en matrice : la copie de SHARED_B ne change pas,
// seuls l'indice et le pas des lectures de B changent.
#ifdef KIRARI_COOPMAT_TILED_B
#ifdef KIRARI_COOPMAT_M8
#error "KIRARI_COOPMAT_TILED_B : tuiles 16 × 16 × 16 seulement"
#endif
const uint TILED_B = 1u;
#else
const uint TILED_B = 0u;
#endif

layout(local_size_x_id = 31) in;

layout(constant_id = 0) const uint TX = 0;
layout(constant_id = 1) const uint TY = 0;
layout(constant_id = 2) const uint TR = 0;
layout(constant_id = 3) const uint LX = 0;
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
layout(constant_id = 16) const uint KH = 1;
layout(constant_id = 17) const uint KW = 1;
layout(constant_id = 18) const uint SH = 1;
layout(constant_id = 19) const uint SW = 1;
layout(constant_id = 20) const uint DH = 1;
layout(constant_id = 21) const uint DW = 1;
layout(constant_id = 22) const uint PT = 0;
layout(constant_id = 23) const uint PL = 0;
layout(constant_id = 24) const uint GROUPS = 1;
layout(constant_id = 25) const uint ACT = 0;
layout(constant_id = 26) const float ALPHA = 0.0;
layout(constant_id = 27) const float LO = 0.0;
layout(constant_id = 28) const float HI = 0.0;
layout(constant_id = 29) const uint RESIDUAL = 0;
layout(constant_id = 30) const uint TM = 2;
layout(constant_id = 32) const uint SGS = 32;
layout(constant_id = 33) const uint KC = 16;
layout(constant_id = 34) const uint SPACE = 0;      // DepthToSpace fondu : blocs de SPACE × SPACE
layout(constant_id = 35) const uint SPACE_CRD = 0;  // 1 : ordre CRD, 0 : DCR
layout(constant_id = 36) const uint SHARED_B = 0;   // 1 : B de l'étape en mémoire partagée, comme A
// 1 : épilogue en registres (au choix de l'autotuner) ; l'hôte ne le propose que pour une sortie
// float16 en Nhwc16 sans DepthToSpace ni porte, un résiduel float16 en Nhwc16, pas de PRelu, et
// COUT multiple de 16. Le biais est alors rangé en 16 lignes identiques de NP floats, suivies
// de l'identité 16 × 16 en float16.
layout(constant_id = 37) const uint DIRECT_EPI = 0;
// 1 : tuiles 2D avec halo (V5, au choix de l'autotuner, pas 1 ou 2 et SHARED_B = 0 exigés). Un groupe
// couvre SUBGROUPS × TM lignes de 16 pixels ; pour chaque paquet de KC canaux, la fenêtre de ces
// lignes et de leur halo ((KH − 1) × DH lignes, (KW − 1) × DW colonnes, au pas de la Conv) est copiée une
// fois en mémoire partagée, puis les KH × KW prises y lisent leurs tuiles A décalées, au lieu d'une
// copie par prise. En pas 2, chaque ligne de la fenêtre est rangée colonnes paires puis impaires, comme la
// tuile d'entrée des noyaux CUDA (gpu/nvidia/kernels/conv/conv.cuh) : les 16 pixels d'une tuile A restent
// voisins, lus au pas d'un pixel.
layout(constant_id = 38) const uint HALO = 0;
// Tuiles de 16 canaux de sortie par groupe (V1, découpage des canaux) : 0, toutes ; sinon NTG,
// diviseur de NT, et la grille en z compte N × NT / NTG groupes (l'image, puis la part des canaux).
layout(constant_id = 39) const uint NTG = 0;
// Tranches de K (découpe de K) : 1, aucune ; sinon la grille en z compte SPLIT fois N × NT / NTW groupes, la
// tranche en premier rang, et chaque groupe parcourt les étapes [s × STEPS / SPLIT, (s + 1) × STEPS / SPLIT).
// L'hôte ne la propose qu'avec HALO = 0 et DIRECT_EPI = 0, jamais dans la variante _m8.
layout(constant_id = 40) const uint SPLIT = 1;
// 1 : poids rangés par tuiles de 16 × 16 et en colonnes dans chaque tuile (net/weights.h,
// matrix_weights_columns ; essai --vk-weights-columns, Target::weights_columns). Même ordre des tuiles que
// TILED_B, donc même copie de SHARED_B ; seul le sens de lecture de chaque tuile change.
layout(constant_id = 41) const uint B_COLS = 0;
// 1 : l'épilogue par la mémoire partagée écrit huit canaux float16 d'un pixel d'un coup (16 octets, les lignes
// de store_output des noyaux CUDA) quand la sortie est en float16 et en Nhwc16 sans DepthToSpace, au lieu d'un
// demi par invocation ; mêmes valeurs, même arrondi (to_half4), donc la même sortie. Recette
// Target::store16, posée sur matrices coopératives (backend.cpp) ; la constante 41 l'est aussi, à 0 sans
// poids en colonnes.
layout(constant_id = 42) const uint STORE16 = 0;

const uint NT = (COUT + 15u) / 16u;
const uint NP = NT * 16u;
const uint NTW = NTG == 0u ? NT : NTG;  // tuiles de canaux du groupe
const uint SUBGROUPS = gl_WorkGroupSize.x / SGS;
const uint TPIX = KIRARI_TILE_M;                   // pixels d'une tuile : lignes de A et des sommes
const uint TC = TPIX * 16u;                     // valeurs d'une tuile de sommes
const uint BM = SUBGROUPS * TM * TPIX;
const uint QA = KC / 8u;                        // uvec4 de canaux par pixel et par étape
const uint AS = QA + (QA / 4u + 1u) / 2u;      // pas d'une ligne de A, en uvec4 (+1 dès KC = 32)
const uint ROWS = SUBGROUPS * TM;               // HALO : lignes de 16 pixels d'un groupe
const uint HWID = 15u * SW + (KW - 1u) * DW + 1u;  // HALO : largeur de la fenêtre
const uint HEVEN = SW == 2u ? (HWID + 1u) / 2u : HWID;  // HALO, pas 2 : colonnes paires, rangées d'abord
const uint HPIX = ((ROWS - 1u) * SH + (KH - 1u) * DH + 1u) * HWID;  // HALO : pixels de la fenêtre
const uint ABUF = (HALO == 1u ? HPIX : BM) * AS;  // un tampon de A
// Canaux de K par prise : ceux de x complétés à 16. CXP n'est que le pas de pixel de x, plus large quand x
// est une tranche de canaux de son parent (sortie de Split, entrée d'un Concat rangée en place).
const uint CKP = (CIN + 15u) / 16u * 16u;
const uint CSTEPS = CKP / KC;
const uint TAPS = KH * KW;
const uint STEPS = TAPS * CSTEPS;
const uint QB = KC * NP / 8u;                   // uvec4 de B par étape
const uint BBUF = SHARED_B == 1u ? QB : 1u;     // un tampon de B
// Lecture de B dans le tampon des poids, en demis : début de la tuile (k, j) (k multiple de 16) et pas.
const uint B_TILES = (TILED_B == 1u || B_COLS == 1u) ? 1u : 0u;
const uint B_STRIDE = B_TILES == 1u ? 16u : NP;
uint b_at(uint k, uint j) { return k * NP + j * (B_TILES == 1u ? 256u : 16u); }
// La même en mémoire partagée (SHARED_B), en uvec4, la ligne c16 de l'étape.
const uint BS_STRIDE = B_TILES == 1u ? 2u : NP / 8u;
uint bs_at(uint buf, uint c16, uint j) { return buf * BBUF + c16 * (NP / 8u) + j * (B_TILES == 1u ? 32u : 2u); }
// Une tuile de B, dans le sens de son rangement (le sens d'un coopMatLoad est une constante du module).
#define KIRARI_LOAD_B(b, buf, at, stride)                                       \
  if (B_COLS == 1u) {                                                          \
    coopMatLoad(b, buf, at, stride, gl_CooperativeMatrixLayoutColumnMajor);    \
  } else {                                                                     \
    coopMatLoad(b, buf, at, stride, gl_CooperativeMatrixLayoutRowMajor);       \
  }

layout(std430, binding = 0) readonly buffer Source { uvec4 v[]; } src4;
layout(std430, binding = 1) readonly buffer Weights { float16_t w[]; } weights;
layout(std430, binding = 1) readonly buffer WeightsV { uvec4 v[]; } weights4;
layout(std430, binding = 2) readonly buffer Bias { float v[]; } bias;
layout(std430, binding = 2) readonly buffer BiasH { float16_t v[]; } bias_h;  // identité de DIRECT_EPI
layout(std430, binding = 3) readonly buffer Slope { float v[]; } slope;
KIRARI_NET_BUFFER(4, res, readonly)
KIRARI_NET_BUFFER(5, dst, writeonly)
layout(std430, binding = 4) readonly buffer ResQ { uvec4 v[]; } res4;    // STORE16 : huit float16
layout(std430, binding = 5) writeonly buffer DstQ { uvec4 v[]; } dst4;  // STORE16 : huit float16
#ifndef KIRARI_COOPMAT_M8
// Sommes partielles de la découpe de K, rangées comme net_conv_reduce les lit.
layout(std430, binding = 6) writeonly buffer Partial { float v[]; } partial;
#endif

// Un seul tampon de A pour les tuiles à halo d'un seul paquet de canaux : le second n'y serait jamais écrit, et
// sa mémoire partagée retiendrait des groupes hors du SM.
const uint ABUFS = HALO == 1u && CSTEPS == 1u ? 1u : 2u;
shared uvec4 tile_a[ABUFS * ABUF];
shared uvec4 tile_b[2u * BBUF];
shared float tile_c[SUBGROUPS * TC];

// Les demi-flottants d'indice ≥ valid d'un paquet de 8 (un uvec4) mis à zéro.
uvec4 keep_halves(uvec4 v, uint valid) {
  for (uint k = 0u; k < 4u; ++k) {
    if (2u * k >= valid) {
      v[k] = 0u;
    } else if (2u * k + 1u >= valid) {
      v[k] &= 0xFFFFu;
    }
  }
  return v;
}

// x au pixel (y, x) et au canal c, pour la porte de SPAN (sortie de la forme de x).
float source_at(uint n, uint c, uint y, uint x) {
  uint e = ((n * HIN + y) * WIN + x) * CXP + c;
  vec2 h = unpackHalf2x16(src4.v[e / 8u][(e % 8u) / 2u]);
  return (e & 1u) == 0u ? h.x : h.y;
}

// L'épilogue d'une somme du canal co (biais s'il n'est pas déjà sommé, résiduel, activation, porte de SPAN),
// lu en r pour le résiduel quand l'appelant l'a déjà.
float finish(float sum, uint n, uint co, uint oy, uint ox, TDesc rd, float r) {
#if defined(KIRARI_COOPMAT_ACC16) || defined(KIRARI_COOPMAT_M8)
  // Les sommes float16, comme celles de la variante _m8, ne partent jamais du biais (initialisation sous #if
  // plus bas) : il s'ajoute toujours ici, quel que soit DIRECT_EPI (C49-03).
  float v = sum + bias.v[co];
#else
  float v = sum + (DIRECT_EPI == 1u ? 0.0 : bias.v[co]);  // biais déjà sommé
#endif
  if (RESIDUAL == 1u) v += r;
  v = net_activate(ACT, v, ALPHA, LO, HI, ACT == kActPrelu ? slope.v[co] : 0.0);
  if (RESIDUAL == 2u) v *= source_at(n, co, oy, ox) + r;
  return v;
}

// Sortie float16 en Nhwc16 sans DepthToSpace (STORE16) : huit canaux d'un pixel contigus, alignés sur 16
// octets (CYP multiple de 16, vues de canaux à des décalages multiples de 16) ; résiduel lu de même s'il est
// rangé ainsi.
const bool WIDE_OUT = STORE16 == 1u && TY == 1u && LY == 1u && SPACE <= 1u && SPLIT == 1u;
// Sommes partielles de la découpe de K rangées en colonnes dans tile_c (voir l'épilogue) ; le module M8 n'écrit
// jamais de partielles.
#ifndef KIRARI_COOPMAT_M8
const bool PARTIAL_COLS = SPLIT > 1u;
// Sortie en Nchw (celle d'un réseau, rangée en plans) : la tuile rangée en colonnes elle aussi, pour que des
// invocations voisines écrivent des pixels voisins d'un même plan ; rangée en lignes, chacune écrivait dans un
// autre plan (avec un DepthToSpace fondu en ordre DCR aussi). Mêmes valeurs, même sortie.
const bool COLS_OUT = LY == 0u && SPLIT == 1u;
#else
const bool PARTIAL_COLS = false;
const bool COLS_OUT = false;
#endif
const bool WIDE_RES = TR == 1u && LR == 1u && RESIDUAL != 0u;

// STORE16 : les huit canaux c0… du pixel p de la tuile (sommes en tile_c dès e0), une écriture de 16 octets ;
// la fin d'une tuile au-delà de COUT, canal par canal.
void store8(uint n, uint p, uint c0, uint e0, TDesc yd, TDesc rd) {
  const uint oy = p / WOUT;
  const uint ox = p % WOUT;
  float r[8];
  if (WIDE_RES && c0 + 8u <= COUT) {
    const uvec4 q = res4.v[t_index(rd, n, c0, oy, ox) / 8u];
    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
      const vec2 h = unpackHalf2x16(q[k]);
      r[2u * k] = h.x;
      r[2u * k + 1u] = h.y;
    }
  } else {
    [[unroll]] for (uint c = 0u; c < 8u; ++c)
      r[c] = RESIDUAL != 0u && c0 + c < COUT ? KIRARI_LOAD(res, TR, t_index(rd, n, c0 + c, oy, ox)) : 0.0;
  }
  float v[8];
  [[unroll]] for (uint c = 0u; c < 8u; ++c)
    v[c] = c0 + c < COUT ? finish(tile_c[e0 + c], n, c0 + c, oy, ox, rd, r[c]) : 0.0;
  if (c0 + 8u <= COUT) {
    const f16vec4 a = to_half4(vec4(v[0], v[1], v[2], v[3]));
    const f16vec4 b = to_half4(vec4(v[4], v[5], v[6], v[7]));
    dst4.v[t_index(yd, n, c0, oy, ox) / 8u] =
        uvec4(packFloat2x16(a.xy), packFloat2x16(a.zw), packFloat2x16(b.xy), packFloat2x16(b.zw));
    return;
  }
  for (uint c = 0u; c < 8u && c0 + c < COUT; ++c) KIRARI_STORE(dst, TY, t_index(yd, n, c0 + c, oy, ox), v[c])
}

// A de l'étape s dans le tampon buf : invocations consécutives sur des uvec4 consécutifs d'un
// pixel, puis du pixel suivant (lectures contiguës quand KC = cinp).
// Le paquet i (pixel i / QA, huit canaux) de A à l'étape s : son indice dans src4, ou kNoA hors de l'image et
// au-delà de CIN (zéro).
const uint kNoA = 0xFFFFFFFFu;
uint a_index(uint i, uint n, uint first_pixel, uint s) {
  uint c0 = (s % CSTEPS) * KC;
  uint tap = s / CSTEPS;
  uint ky = tap / KW;
  uint kx = tap % KW;
  uint c = c0 + (i % QA) * 8u;
  uint p = first_pixel + i / QA;
  int iy = int((p / WOUT) * SH + ky * DH) - int(PT);
  int ix = int((p % WOUT) * SW + kx * DW) - int(PL);
  bool inside = p < HOUT * WOUT && c < CIN && iy >= 0 && iy < int(HIN) && ix >= 0 && ix < int(WIN);
  return inside ? (((n * HIN + uint(iy)) * WIN + uint(ix)) * CXP + c) / 8u : kNoA;
}

// Le paquet lu (raw, lu à l'indice 0 pour kNoA) tel que la tuile le prend : zéro hors de l'image, demis
// au-delà de CIN mis à zéro.
uvec4 a_value(uvec4 raw, uint at, uint i, uint s) {
  const uint c = (s % CSTEPS) * KC + (i % QA) * 8u;
  if (at == kNoA) return uvec4(0u);
  return CIN % 8u != 0u && c + 8u > CIN ? keep_halves(raw, CIN - c) : raw;
}

void stage_a(uint buf, uint n, uint first_pixel, uint s) {
  for (uint i = gl_LocalInvocationIndex; i < BM * QA; i += gl_WorkGroupSize.x) {
    const uint at = a_index(i, n, first_pixel, s);
    tile_a[buf * ABUF + (i / QA) * AS + i % QA] = a_value(src4.v[at == kNoA ? 0u : at], at, i, s);
  }
}

// Paquets de A par invocation et par étape : ceux de l'étape suivante lus en registres avant les produits de
// l'étape, sans condition (indice 0 pour un paquet nul, choisi après), et rangés en mémoire partagée après
// eux. Rangé aussitôt lu (stage_a), chaque paquet faisait attendre sa lecture avant les produits, que le
// compilateur ne peut avancer devant le rangement (même tableau partagé) ; une lecture sous condition la
// faisait attendre aussi à la sortie de sa branche (ISA RADV). La latence de la mémoire n'était cachée que
// par les autres groupes, rares sur les petites grilles.
const uint A_PER = (BM * QA + gl_WorkGroupSize.x - 1u) / gl_WorkGroupSize.x;

// HALO : la colonne de la fenêtre rangée à la place h de sa ligne, et la place de la colonne w (pas 2 : les
// paires d'abord).
uint halo_column(uint h) { return SW == 2u ? (h < HEVEN ? 2u * h : 2u * (h - HEVEN) + 1u) : h; }
uint halo_place(uint w) { return SW == 2u ? (w & 1u) * HEVEN + (w >> 1u) : w; }

// HALO : le paquet i (point i / QA de la fenêtre, huit canaux) du paquet de canaux chunk, pour les lignes de
// sortie row0… du groupe et ses colonnes x0… : son indice dans src4, ou kNoA hors de l'image et au-delà de
// CIN (zéro).
uint halo_index(uint i, uint n, uint row0, uint x0, uint chunk) {
  uint hp = i / QA;
  uint c = chunk * KC + (i % QA) * 8u;
  int iy = int(row0 * SH + hp / HWID) - int(PT);
  int ix = int(x0 * SW + halo_column(hp % HWID)) - int(PL);
  bool inside = c < CIN && iy >= 0 && iy < int(HIN) && ix >= 0 && ix < int(WIN);
  return inside ? (((n * HIN + uint(iy)) * WIN + uint(ix)) * CXP + c) / 8u : kNoA;
}

// Le paquet lu (raw, lu à l'indice 0 pour kNoA) tel que la fenêtre le prend.
uvec4 halo_value(uvec4 raw, uint at, uint i, uint chunk) {
  const uint c = chunk * KC + (i % QA) * 8u;
  if (at == kNoA) return uvec4(0u);
  return CIN % 8u != 0u && c + 8u > CIN ? keep_halves(raw, CIN - c) : raw;
}

// HALO : la fenêtre du paquet de canaux chunk dans le tampon buf, d'un coup (la première).
void stage_halo(uint buf, uint n, uint row0, uint x0, uint chunk) {
  for (uint i = gl_LocalInvocationIndex; i < HPIX * QA; i += gl_WorkGroupSize.x) {
    const uint at = halo_index(i, n, row0, x0, chunk);
    tile_a[buf * ABUF + (i / QA) * AS + i % QA] = halo_value(src4.v[at == kNoA ? 0u : at], at, i, chunk);
  }
}

// HALO, quatre sous-groupes au plus d'une tuile de lignes chacun (TM = 1) et plusieurs paquets de canaux : la
// fenêtre suivante lue en registres avant les produits du paquet courant et rangée après eux, comme A_PER, et
// les prises déroulées. Rangée aussitôt lue (stage_halo), elle faisait attendre ses lectures avant les produits.
// RIFE 4.25 et DistilDRBA en 1080p, RTX 4070 Ti, profil par dispatch : 128 → 128 en 34 × 60, 24,6 → 18,4 µs ;
// 192 → 192 en 17 × 30, 20 → 13 µs. Ailleurs, elles coûtaient plus qu'elles ne cachaient : avec TM = 2, 64 → 64
// en 136 × 240, 45,1 → 46,1 µs, et 32 → 32 en 272 × 480 (un seul paquet), 41,5 → 50,7 µs ; à huit
// sous-groupes (192 → 192 en 34 × 60, 60 Kio partagés, un groupe par SM), 35,3 → 41,0 µs. Le chemin d'avant y
// reste.
const bool AHEAD = HALO == 1u && TM == 1u && SUBGROUPS <= 4u && CSTEPS > 1u;
const uint H_PER = AHEAD ? (HPIX * QA + gl_WorkGroupSize.x - 1u) / gl_WorkGroupSize.x : 1u;
// B de l'étape s dans le tampon buf : ses KC lignes de NP poids se suivent dans le tampon des
// poids (ses KC / 16 rangées de tuiles avec TILED_B), copiées d'un bloc.
uint b_index(uint s, uint i) {
  return ((s / CSTEPS) * CKP + (s % CSTEPS) * KC) * (NP / 8u) + i;
}

void stage_b(uint buf, uint s) {
  for (uint i = gl_LocalInvocationIndex; i < QB; i += gl_WorkGroupSize.x) tile_b[buf * BBUF + i] = weights4.v[b_index(s, i)];
}

// B de l'étape suivante (SHARED_B) en registres pendant les produits, comme A (A_PER).
const uint B_PER = SHARED_B == 1u ? (QB + gl_WorkGroupSize.x - 1u) / gl_WorkGroupSize.x : 1u;

void main() {
  // La sortie stockée : celle du DepthToSpace fondu quand SPACE > 1.
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  const TDesc rd = TDesc(N, COUT, HOUT, WOUT, LR, CRP);
  const uint zs = N * (NT / NTW);            // groupes en z d'une tranche de K
  const uint split = gl_WorkGroupID.z / zs;  // tranche de K du groupe
  const uint s_begin = split * STEPS / SPLIT;
  const uint s_end = (split + 1u) * STEPS / SPLIT;
  uint n = (gl_WorkGroupID.z % zs) % N;
  uint j0 = ((gl_WorkGroupID.z % zs) / N) * NTW;  // première tuile de canaux du groupe
  uint first_pixel = gl_WorkGroupID.x * BM;
  uint sg = gl_SubgroupID;
  // HALO : le groupe (x, y) couvre les colonnes x0… x0 + 15 des lignes row0… row0 + ROWS − 1.
  uint x0 = gl_WorkGroupID.x * 16u;
  uint row0 = gl_WorkGroupID.y * ROWS;

  coopmat<ACC_T, gl_ScopeSubgroup, KIRARI_TILE_M, 16, gl_MatrixUseAccumulator> acc[TM * NTW];
  [[unroll]] for (uint i = 0u; i < TM * NTW; ++i) {
    acc[i] = coopmat<ACC_T, gl_ScopeSubgroup, KIRARI_TILE_M, 16, gl_MatrixUseAccumulator>(0.0);
  }
#if !defined(KIRARI_COOPMAT_ACC16) && !defined(KIRARI_COOPMAT_M8)
  if (DIRECT_EPI == 1u) {
    // Les sommes partent du biais (16 lignes identiques), ajouté ainsi sans addition de matrices.
    [[unroll]] for (uint i = 0u; i < TM * NTW; ++i)
      coopMatLoad(acc[i], bias.v, (j0 + i % NTW) * 16u, NP, gl_CooperativeMatrixLayoutRowMajor);
  }
#endif
#ifndef KIRARI_COOPMAT_M8
  if (HALO == 1u) {
    stage_halo(0u, n, row0, x0, 0u);
    barrier();
    for (uint chunk = 0u; chunk < CSTEPS; ++chunk) {
      uint buf = chunk & 1u;
      const bool more = chunk + 1u < CSTEPS;
      uvec4 next_h[H_PER];
      uint next_at[H_PER];
      if (AHEAD) {
        [[unroll]] for (uint q = 0u; q < H_PER; ++q) {
          // Au-delà du dernier paquet, le dernier, et après le dernier paquet de canaux, l'indice 0 : lectures et
          // rangements sans condition, qu'une branche ferait descendre après les produits.
          const uint i = min(gl_LocalInvocationIndex + q * gl_WorkGroupSize.x, HPIX * QA - 1u);
          next_at[q] = more ? halo_index(i, n, row0, x0, chunk + 1u) : kNoA;
          next_h[q] = src4.v[next_at[q] == kNoA ? 0u : next_at[q]];
        }
      } else if (more) {
        stage_halo(buf ^ 1u, n, row0, x0, chunk + 1u);
      }
      // Les produits d'une prise sur la fenêtre de buf. Déroulées (AHEAD), comme les noyaux « resident » de
      // DistilDRBA en CUDA (gpu/nvidia/nets/drba/coarse.cu, TapUnroll), le compilateur avance les lectures de B
      // d'une prise devant les produits de la précédente, autant que ses registres le permettent.
#define KIRARI_HALO_TAP(tap)                                                                                    \
  {                                                                                                             \
    uint ky = (tap) / KW;                                                                                       \
    uint kx = (tap) % KW;                                                                                       \
    uint k0 = (tap) * CKP + chunk * KC;                                                                         \
    [[unroll]] for (uint c16 = 0u; c16 < KC; c16 += 16u) {                                                     \
      coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a[TM];                                       \
      [[unroll]] for (uint t = 0u; t < TM; ++t) {                                                              \
        uint hp = ((sg * TM + t) * SH + ky * DH) * HWID + halo_place(kx * DW);                                  \
        coopMatLoad(a[t], tile_a, buf * ABUF + hp * AS + c16 / 8u, AS, gl_CooperativeMatrixLayoutRowMajor);    \
      }                                                                                                         \
      [[unroll]] for (uint jl = 0u; jl < NTW; ++jl) {                                                          \
        uint j = j0 + jl;                                                                                       \
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b;                                         \
        KIRARI_LOAD_B(b, weights.w, b_at(k0 + c16, j), B_STRIDE)                                               \
        [[unroll]] for (uint t = 0u; t < TM; ++t) acc[t * NTW + jl] = coopMatMulAdd(a[t], b, acc[t * NTW + jl]); \
      }                                                                                                         \
    }                                                                                                           \
  }
      if (AHEAD) {
        [[unroll]] for (uint tap = 0u; tap < TAPS; ++tap) KIRARI_HALO_TAP(tap)
        [[unroll]] for (uint q = 0u; q < H_PER; ++q) {
          const uint i = min(gl_LocalInvocationIndex + q * gl_WorkGroupSize.x, HPIX * QA - 1u);
          // L'autre tampon, clos par la barrière du paquet précédent, n'est plus lu après le dernier paquet.
          tile_a[(buf ^ 1u) * ABUF + (i / QA) * AS + i % QA] = halo_value(next_h[q], next_at[q], i, chunk + 1u);
        }
      } else {
        for (uint tap = 0u; tap < TAPS; ++tap) KIRARI_HALO_TAP(tap)
      }
#undef KIRARI_HALO_TAP
      barrier();
    }
  }
#endif
  if (HALO == 0u) stage_a(0u, n, first_pixel, s_begin);
  if (SHARED_B == 1u) stage_b(0u, s_begin);
  if (HALO == 0u) barrier();
  for (uint s = s_begin; s < (HALO == 1u ? 0u : s_end); ++s) {
    uint buf = (s - s_begin) & 1u;
    // L'autre tampon a été lu à l'étape s − 1, avant la barrière qui l'a close.
    const bool more = s + 1u < s_end;
    uvec4 next_a[A_PER];
    uint next_at[A_PER];
    [[unroll]] for (uint q = 0u; q < A_PER; ++q) {
      // Au-delà du dernier paquet, le dernier (même valeur, même place) : lectures et rangements sans condition,
      // qu'une branche ferait descendre après les produits.
      const uint i = min(gl_LocalInvocationIndex + q * gl_WorkGroupSize.x, BM * QA - 1u);
      next_at[q] = more ? a_index(i, n, first_pixel, s + 1u) : kNoA;
      next_a[q] = src4.v[next_at[q] == kNoA ? 0u : next_at[q]];
    }
    uvec4 next_b[B_PER];
    if (SHARED_B == 1u) {
      // À la dernière étape, l'étape courante relue (indice valide), rangée dans un tampon que rien ne relit.
      const uint sb = more ? s + 1u : s;
      [[unroll]] for (uint q = 0u; q < B_PER; ++q)
        next_b[q] = weights4.v[b_index(sb, min(gl_LocalInvocationIndex + q * gl_WorkGroupSize.x, QB - 1u))];
    }
    uint k0 = (s / CSTEPS) * CKP + (s % CSTEPS) * KC;
    [[unroll]] for (uint c16 = 0u; c16 < KC; c16 += 16u) {
      coopmat<float16_t, gl_ScopeSubgroup, KIRARI_TILE_M, 16, gl_MatrixUseA> a[TM];
      [[unroll]] for (uint t = 0u; t < TM; ++t) {
        coopMatLoad(a[t], tile_a, buf * ABUF + (sg * TM + t) * TPIX * AS + c16 / 8u, AS,
                    gl_CooperativeMatrixLayoutRowMajor);
      }
      uint k = k0 + c16;
      [[unroll]] for (uint jl = 0u; jl < NTW; ++jl) {
        uint j = j0 + jl;
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b;
        if (SHARED_B == 1u) {
          KIRARI_LOAD_B(b, tile_b, bs_at(buf, c16, j), BS_STRIDE)
        } else {
          KIRARI_LOAD_B(b, weights.w, b_at(k, j), B_STRIDE)
        }
        [[unroll]] for (uint t = 0u; t < TM; ++t) acc[t * NTW + jl] = coopMatMulAdd(a[t], b, acc[t * NTW + jl]);
      }
    }
    [[unroll]] for (uint q = 0u; q < A_PER; ++q) {
      const uint i = min(gl_LocalInvocationIndex + q * gl_WorkGroupSize.x, BM * QA - 1u);
      // Sans condition sur more : l'autre tampon, clos par la barrière de l'étape précédente, n'est plus lu après
      // la dernière étape.
      tile_a[(buf ^ 1u) * ABUF + (i / QA) * AS + i % QA] = a_value(next_a[q], next_at[q], i, s + 1u);
    }
    if (SHARED_B == 1u) {
      [[unroll]] for (uint q = 0u; q < B_PER; ++q) {
        tile_b[(buf ^ 1u) * BBUF + min(gl_LocalInvocationIndex + q * gl_WorkGroupSize.x, QB - 1u)] = next_b[q];
      }
    }
    barrier();
  }
  [[unroll]] for (uint t = 0u; t < TM; ++t) {
    // Les pixels de la tuile : count pixels consécutifs dès p0 (une ligne de 16 avec HALO).
    const uint oy_h = row0 + sg * TM + t;
    const uint p0 = HALO == 1u ? oy_h * WOUT + x0 : first_pixel + (sg * TM + t) * TPIX;
    const uint count = HALO == 1u ? (oy_h < HOUT && x0 < WOUT ? min(16u, WOUT - x0) : 0u)
                                  : (p0 < HOUT * WOUT ? min(TPIX, HOUT * WOUT - p0) : 0u);
#if !defined(KIRARI_COOPMAT_ACC16) && !defined(KIRARI_COOPMAT_M8)
    if (DIRECT_EPI == 1u && count == 16u) {
      [[unroll]] for (uint jl = 0u; jl < NTW; ++jl) {
        uint j = j0 + jl;
        // Par sélections, comme plus bas : acc[t * NTW + jl] indexé par t (boucle non déroulée) range tout
        // acc en mémoire scratch dès plus de 8 tuiles, 16 384 octets par sous-groupe à TM = 4 et 64 canaux
        // (ACO, RADV de RDNA 3, Mesa 25.2.8, appareil nul).
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> v = acc[0];
        [[unroll]] for (uint i = 1u; i < TM * NTW; ++i) {
          if (i == t * NTW + jl) v = acc[i];
        }
        if (RESIDUAL == 1u) {
          // v + r sans l'addition de matrices (que le spirv-opt de 2023 ne sait pas optimiser) :
          // la tuile du résiduel, en A, multipliée par l'identité.
          coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> r;
          coopMatLoad(r, res_h.v, (n * HOUT * WOUT + p0) * CRP + j * 16u, CRP,
                      gl_CooperativeMatrixLayoutRowMajor);
          coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> id;
          coopMatLoad(id, bias_h.v, 32u * NP, 16u, gl_CooperativeMatrixLayoutRowMajor);
          v = coopMatMulAdd(r, id, v);
        }
        if (ACT != kActNone) {
          for (int e = 0; e < v.length(); ++e) v[e] = net_activate(ACT, v[e], ALPHA, LO, HI, 0.0);
        }
        // Plafonné comme to_half des autres sorties (C49-01) : coopmat<float16_t>(v) donnerait ±Inf au-delà de
        // ±65 504 sur les tuiles pleines, alors que la tuile incomplète de la même couche écrit ±65 504.
        for (int e = 0; e < v.length(); ++e) v[e] = isnan(v[e]) ? v[e] : clamp(v[e], -65504.0, 65504.0);
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> vh =
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(v);
        coopMatStore(vh, dst_h.v, (n * HOUT * WOUT + p0) * CYP + j * 16u, CYP,
                     gl_CooperativeMatrixLayoutRowMajor);
      }
      continue;
    }
#endif
    [[unroll]] for (uint jl = 0u; jl < NTW; ++jl) {
      uint j = j0 + jl;
      // La tuile prise par indices constants : cette boucle et celle des t ne se déroulent pas (leurs boucles
      // d'écriture ont une longueur inconnue à la compilation), et un seul accès indexé par une variable suffit
      // pour que NIR range tout acc en mémoire scratch au-delà de 256 octets (plus de 8 tuiles de sommes float),
      // chargé puis rangé à chaque étape de K (ISA RADV de RDNA 3 et 4). Ces sélections, elles, se déroulent.
      coopmat<ACC_T, gl_ScopeSubgroup, KIRARI_TILE_M, 16, gl_MatrixUseAccumulator> cur = acc[0];
      [[unroll]] for (uint i = 1u; i < TM * NTW; ++i) {
        if (i == t * NTW + jl) cur = acc[i];
      }
      // Découpe de K : la tuile rangée en colonnes (canal par canal, 16 pixels contigus), pour que des invocations
      // voisines écrivent des pixels voisins du tampon partiel, rangé en Nchw ; rangée en lignes, chacune
      // écrivait au pas d'un plan entier (HOUT × WOUT floats). Le sens d'un coopMatStore se fixe à la
      // compilation, d'où les deux appels.
#ifdef KIRARI_COOPMAT_ACC16
      coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> sum =
          coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(cur);
      // Une somme float16 qui a débordé est ±Inf (puis NaN au calcul suivant) : plafonnée avant l'épilogue (B49-01).
      for (int e = 0; e < sum.length(); ++e) sum[e] = clamp(sum[e], -60000.0, 60000.0);
      if (PARTIAL_COLS || COLS_OUT) {
        coopMatStore(sum, tile_c, sg * TC, 16u, gl_CooperativeMatrixLayoutColumnMajor);
      } else {
        coopMatStore(sum, tile_c, sg * TC, 16u, gl_CooperativeMatrixLayoutRowMajor);
      }
#else
      if (PARTIAL_COLS || COLS_OUT) {
        coopMatStore(cur, tile_c, sg * TC, 16u, gl_CooperativeMatrixLayoutColumnMajor);
      } else {
        coopMatStore(cur, tile_c, sg * TC, 16u, gl_CooperativeMatrixLayoutRowMajor);
      }
#endif
      subgroupMemoryBarrierShared();
      subgroupBarrier();
#ifndef KIRARI_COOPMAT_M8
      if (PARTIAL_COLS) {
        // e = canal × 16 + pixel (rangement en colonnes de tile_c).
        for (uint e = gl_SubgroupInvocationID; e < TC; e += gl_SubgroupSize) {
          const uint pl = e % 16u;
          const uint co = j * 16u + e / 16u;
          if (pl < count && co < COUT) {
            const uint p = p0 + pl;
            partial.v[((split * N + n) * COUT + co) * (HOUT * WOUT) + p] = tile_c[sg * TC + e];
          }
        }
        subgroupBarrier();
        continue;
      }
#endif
      if (WIDE_OUT) {
        // Deux paquets de huit canaux par pixel de la tuile, un par invocation.
        for (uint q = gl_SubgroupInvocationID; q < TC / 8u; q += gl_SubgroupSize) {
          const uint c0 = j * 16u + (q % 2u) * 8u;
          if (q / 2u < count && c0 < COUT) store8(n, p0 + q / 2u, c0, sg * TC + q * 8u, yd, rd);
        }
        subgroupBarrier();
        continue;
      }
      for (uint e = gl_SubgroupInvocationID; e < TC; e += gl_SubgroupSize) {
        // e = pixel × 16 + canal, ou canal × 16 + pixel en colonnes (COLS_OUT).
        const uint pl = COLS_OUT ? e % 16u : e / 16u;
        uint p = p0 + pl;
        uint co = j * 16u + (COLS_OUT ? e / 16u : e % 16u);
        if (pl < count && co < COUT) {
          uint oy = p / WOUT;
          uint ox = p % WOUT;
          const float r = RESIDUAL != 0u ? KIRARI_LOAD(res, TR, t_index(rd, n, co, oy, ox)) : 0.0;
          const float v = finish(tile_c[sg * TC + e], n, co, oy, ox, rd, r);
          KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, oy, ox), v)
        }
      }
      subgroupBarrier();
    }
  }
}
