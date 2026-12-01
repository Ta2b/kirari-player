// Noyaux CUDA de RIFE fusionné (kernels/spec/rife_fused.h) : tout ce que le réseau fait en pleine résolution
// entre ses moteurs TensorRT. Un noyau par bloc remplace DepthToSpace, Resize ×d, mise à l'échelle du flot,
// accumulation, grille, GridSample, Cast, Split/Reshape/Concat et le Resize d'entrée du bloc suivant. Ce
// Resize (échelle 1/d, demi-pixel, linéaire) est une moyenne exacte de 2 × 2 pixels pleine résolution (d ≥ 2)
// ou l'identité (d = 1) : les noyaux n'évaluent le flot et le warp que sur les pixels que le bloc suivant
// lira (4/64 des pixels pour d = 8, 4/16 pour d = 4), puis moyennent. Rien de pleine résolution n'est écrit
// hors de l'entrée du dernier bloc. Les arrondis FP16 du graphe (sortie du Resize, Mul, Add, Cast, Sigmoid…)
// sont reproduits aux mêmes endroits. Une exception voulue : la grille des warps, calculée en FP32 depuis la
// position en pixels et non lue dans le maillage FP16 de l'entrée v1 (A03-20). L'écart au graphe vient de là
// et de l'ordre des sommes.
//
// X_k et Y_k sont rangés en plans (pitch 0, NCHW) ou par pixel (pitch > 0 : les canaux du pixel se suivent,
// complétés de zéros jusqu'à pitch, un multiple de 8). Le second est le format HWC8 de TensorRT en FP16 :
// des blocs construits avec --inputIOFormats=hwc8 --outputIOFormats=hwc8 les lisent et les écrivent tels
// quels, sans les copies de reformatage qui prenaient 41 % du dernier bloc (docs/interpolation.md).
#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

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

dpct::err0 launch_fused_entry(const FusedEntryParams& params, dpct::queue_ptr stream);
dpct::err0 launch_fused_glue(const FusedGlueParams& params, dpct::queue_ptr stream);
dpct::err0 launch_fused_finish(const FusedFinishParams& params, dpct::queue_ptr stream);

}  // namespace kirari::gpu::cuda
