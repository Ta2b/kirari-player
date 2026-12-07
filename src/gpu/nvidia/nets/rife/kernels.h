// Sections : Noyaux du RIFE fusionné ; Noyaux du RIFE v1.
//
// Noyaux CUDA de RIFE fusionné (kernels/spec/rife_fused.h) : tout ce que le réseau fait en pleine résolution
// entre ses blocs natifs (nets/rife/net.h). Un noyau par bloc remplace DepthToSpace, Resize ×d, mise à
// l'échelle du flot, accumulation, grille, GridSample, Cast, Split/Reshape/Concat et le Resize d'entrée du
// bloc suivant. Ce Resize (échelle 1/d, demi-pixel, linéaire) est une moyenne exacte de 2 × 2 pixels pleine
// résolution (d ≥ 2) ou l'identité (d = 1) : les noyaux n'évaluent le flot et le warp que sur les pixels que
// le bloc suivant lira (4/64 des pixels pour d = 8, 4/16 pour d = 4), puis moyennent. Rien de pleine
// résolution n'est écrit hors de l'entrée du dernier bloc. Les arrondis FP16 du graphe (sortie du Resize,
// Mul, Add, Cast, Sigmoid…) sont reproduits aux mêmes endroits. Une exception voulue : la grille des warps,
// calculée en FP32 depuis la position en pixels et non lue dans le maillage FP16 de l'entrée v1 (A03-20).
// L'écart au graphe vient de là et de l'ordre des sommes.
//
// X_k et Y_k sont rangés en plans (pitch 0, NCHW) ou par pixel (pitch > 0 : les canaux du pixel se suivent,
// complétés de zéros jusqu'à pitch, un multiple de 8). Le second est le format HWC8 de TensorRT en FP16 :
// des blocs construits avec --inputIOFormats=hwc8 --outputIOFormats=hwc8 les lisent et les écrivent tels
// quels, sans les copies de reformatage qui prenaient 41 % du dernier bloc (docs/interpolation.md).

#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

// --- Noyaux du RIFE fusionné ---

namespace kirari::gpu::cuda {

// Une source de flot : la sortie Y d'un bloc (52 canaux, yh × yw), dont le DepthToSpace Z (13 canaux,
// 2 yh × 2 yw) est agrandi ×scale vers la pleine résolution.
struct FusedFlowSource {
  const void* y = nullptr;  // FP16
  int height = 0;           // yh
  int width = 0;            // yw
  int scale = 1;            // facteur du Resize de sortie du bloc (32 à 1, puissance de deux)
  int pitch = 0;            // 0 : plans ; sinon canaux par pixel (56 en HWC8)
};

// L'entrée X_0 (15 canaux) : moyenne 2 × 2 de l'image A, de l'image B, de leurs encodages et de l'instant.
struct FusedEntryParams {
  int height = 0;  // pleine résolution
  int width = 0;
  int reduce = 8;  // d_0
  int out_height = 0;
  int out_width = 0;
  const void* input = nullptr;     // 11 plans height × width, FP16
  const void* encode = nullptr;    // 4 plans : l'encodage de A
  const void* encode_b = nullptr;  // 4 plans : celui de B (deux emplacements qui alternent, sans copie)
  void* x = nullptr;               // 15 × out_height × out_width
  int x_pitch = 0;                 // 0 : plans ; 16 : par pixel (HWC8)
  bool encode_hwc4 = false;        // faux : quatre plans
};

// La colle native du dernier bloc écrit seulement ses quatre canaux de flot, groupés par pixel.
inline constexpr int kRifeCompactFlowPitch = 4;

// L'entrée X_k d'un bloc k ≥ 1 (28 canaux) : flot accumulé des blocs 0 à k-1, warp des images et de leurs
// encodages, masque et attributs du bloc k-1.
struct FusedGlueParams {
  int height = 0;
  int width = 0;
  int reduce = 1;  // d_k
  int out_height = 0;
  int out_width = 0;
  int flows = 0;  // blocs 0 à flows-1 : 1 à 4
  FusedFlowSource
      source[4]{};  // NOLINT(modernize-avoid-c-arrays) : std::array n'est pas appelable depuis un noyau
  const void* input = nullptr;
  const void* encode = nullptr;    // A
  const void* encode_b = nullptr;  // B
  void* x = nullptr;
  int x_pitch = 0;           // 0 : plans ; 32 : HWC8 ; 4 : flot seul, colle native du dernier bloc
  bool encode_hwc4 = false;  // faux : quatre plans
};

// La fin : flot du dernier bloc ajouté, puis soit l'image (warp des deux images, masque sigmoïde, mélange),
// soit le flot final et le masque (la variante mouvement de RIFE, dont le warp est refait par la chaîne).
struct FusedFinishParams {
  int height = 0;
  int width = 0;
  const void* input = nullptr;
  const void* x_last = nullptr;  // flot compact, ou canaux 24–27 de X
  const void* y_last = nullptr;  // sortie du dernier bloc : 52 canaux à (height / 2) × (width / 2)
  int y_height = 0;
  int y_width = 0;
  int x_pitch = 0;  // 0 : plans ; 32 : HWC8 ; 4 : flot compact
  int y_pitch = 0;
  void* image = nullptr;  // 3 plans, ou nul
  void* flow = nullptr;   // 4 plans (variante mouvement)
  void* mask = nullptr;   // 1 plan (variante mouvement)
  int cubic = 0;          // 1 : warp de l'image en Catmull-Rom (kernels::RifeWarp), sinon bilinéaire
  // La fenêtre de l'image source dans le tenseur rempli (kernels::rife_window) : le warp de l'image y est
  // borné, sans lire la bordure noire (C03-03). Le tenseur entier si l'appelant ne la connaît pas.
  int window_left = 0;
  int window_top = 0;
  int window_width = 0;
  int window_height = 0;
};

// La fenêtre de p, ou le tenseur entier si elle est vide (l'appelant ne la connaît pas) : sans ce repli, la
// prise bornait à [0, -1] et lisait avant le plan. Pour la fin et pour la dernière couche native qui la fait.
inline FusedFinishParams with_window(FusedFinishParams p) {
  if (p.window_width <= 0 || p.window_height <= 0) {
    p.window_left = 0;
    p.window_top = 0;
    p.window_width = p.width;
    p.window_height = p.height;
  }
  return p;
}

cudaError_t launch_fused_entry(const FusedEntryParams& params, cudaStream_t stream);
cudaError_t launch_fused_glue(const FusedGlueParams& params, cudaStream_t stream);
cudaError_t launch_fused_finish(const FusedFinishParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda

// --- Noyaux du RIFE v1 ---

// Noyaux CUDA de RIFE, sur des images RGB FP16 déjà ingérées à la taille de travail (libre, celle
// que la chaîne choisit) :
//   - l'entrée de RIFE (kernels/spec/rife.h) : 11 plans remplis au multiple de 64, image a,
//     image b, instant t, grilles et pas, noir de studio autour de la fenêtre ;
//   - le recadrage de la sortie remplie vers la fenêtre ;
//   - les mesures d'une paire (kernels/spec/detect.h) sur la luma tirée du RGB : somme des
//     écarts pour la coupe de scène, pire bloc 16 × 16 pour les dessins tenus (kernels/spec/detect.h).
// RIFE reçoit le RGB de la chaîne (matrice de la source) et sa sortie part telle quelle vers
// SPAN : pas d'aller-retour YUV, les deux réseaux voient le même espace.

namespace kirari::gpu::cuda {

struct RifeInputParams {
  const void* a = nullptr;  // 1 × 3 × height × width, FP16
  const void* b = nullptr;
  int width = 0;  // fenêtre de l'image
  int height = 0;
  int padded_width = 0;  // rife_geometry
  int padded_height = 0;
  int left = 0;
  int top = 0;
  float black = 0.0F;     // noir de studio en RGB : 0 en plage limitée, 16/255 en plage pleine
  float time = 0.5F;      // instant t, 0 < t < 1
  void* input = nullptr;  // 1 × planes × padded_height × padded_width, FP16
  // 11 pour RIFE ; 7 pour RIFE v2 (images et instant, sans grilles) ; 6 : les deux images seules.
  int planes = 11;
  bool mesh = true;  // faux : le maillage (plans 7 à 10) déjà écrit reste tel quel (rife_pair)
  // Vrai : le bord recopie le pixel le plus proche de la fenêtre au lieu du noir (l'entrée de GMFSS).
  bool replicate = false;
};

cudaError_t launch_rife_input(const RifeInputParams& params, cudaStream_t stream);

struct RifeCropParams {
  const void* padded = nullptr;  // 1 × 3 × padded_height × padded_width, FP16
  int padded_width = 0;
  int padded_height = 0;
  int left = 0;
  int top = 0;
  int width = 0;
  int height = 0;
  void* out = nullptr;  // 1 × 3 × height × width, FP16
};

cudaError_t launch_rife_crop(const RifeCropParams& params, cudaStream_t stream);

// Réduction Area de trois plans RGB FP16 (kernels/spec/resample.h) : chaque pixel de sortie moyenne
// l'empreinte [x·sx, (x+1)·sx) × [y·sy, (y+1)·sy) de l'entrée, chaque pixel pondéré par son recouvrement.
// L'échelle par paire (upscale_half.cpp) réduit ainsi a et b de moitié avant le second RIFE.
struct AreaReduceParams {
  const void* in = nullptr;  // 1 × 3 × in_height × in_width, FP16
  int in_width = 0;
  int in_height = 0;
  void* out = nullptr;  // 1 × 3 × out_height × out_width, FP16, au plus la taille de l'entrée
  int out_width = 0;
  int out_height = 0;
};

cudaError_t launch_area_reduce(const AreaReduceParams& params, cudaStream_t stream);

// Agrandissement Spline36 (kernels/spec/resample.h, support 3, six prises par axe, bords en miroir, centres
// alignés comme zimg) : l'image du milieu de GMFSS, faite à la taille de RIFE, portée à celle du travail
// pour le warp (upscale_gmfss.cpp, make_middle). Mêmes champs que la réduction, la sortie au moins aussi
// grande.
cudaError_t launch_spline36_enlarge(const AreaReduceParams& params, cudaStream_t stream);

// Mesures d'une paire : total = Σ |Ya − Yb| (Y en [0, 1], BT.709 sur le RGB), worst = pire bloc
// 16 × 16, moyenne des écarts × levels × 256 tronquée (1/256 de niveau 8 bits). Les deux sorties
// sont remises à zéro par l'appelant avant le lancement.
struct PairDiffParams {
  const void* a = nullptr;  // 1 × 3 × height × width, FP16
  const void* b = nullptr;
  int width = 0;
  int height = 0;
  float levels = 219.0F;  // pas de luma 8 bits entre noir et blanc : 219 limitée, 255 pleine
  // Coefficients de luma de la matrice de la source (kernels/spec/color.h) : la luma mesurée est celle du
  // flux (kernels/spec/detect.h), BT.601 pour un DVD, pas toujours BT.709 (B03-06).
  float kr = 0.2126F;
  float kb = 0.0722F;
  double* total = nullptr;
  unsigned int* worst = nullptr;
  unsigned int* blocks = nullptr;  // l'écart de chaque bloc, ligne par ligne, comme worst ; nul : non écrit
  // KIRARI_AB_ORDERED_REDUCTIONS : la somme de chaque bloc, ligne par ligne, additionnées ensuite dans un
  // ordre fixe (io/ordered_sum.cuh) ; nul : total par atomicAdd, dans l'ordre des blocs.
  float* partials = nullptr;
};

cudaError_t launch_pair_diff(const PairDiffParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
