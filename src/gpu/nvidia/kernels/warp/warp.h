// Le warp CUDA, côté hôte : le warp générique de la bibliothèque, puis le warp final et le mélange de deux
// images. Les noyaux et les prises : warp.cu, warp.cuh.
#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/io/ring_surface.h"

namespace kirari::gpu::cuda {

// --- Warp générique (bibliothèque) ---
//
// Bibliothèque de warp CUDA, côté hôte (lot E, docs/warp-lib.md) : le warp générique d'une image par un flot
// de n'importe quelle source et à n'importe quelle échelle, avec masque de confiance facultatif. Les noyaux
// spécialisés (la colle de RIFE fusionné) prennent directement les briques de warp.cuh ; ce point
// d'entrée sert les clients qui n'ont pas besoin d'un noyau à eux : TemporalFix (lot B, étape 2), la
// composition par calques, le décalage des tuiles, le banc du flot NVOF.

// Un flot. Soit un tenseur FP16 (dx, dy aux canaux channel et channel + 1) de height × width points, rangé en
// plans (pitch 0) ou par point (pitch canaux), agrandi d'un facteur scale jusqu'à l'image en bilinéaire
// demi-pixel (le Resize de RIFE) et multiplié par gain : la sortie d'un bloc de RIFE (gain = scale), un flot
// NVOF en grille 4 (scale 4, gain 1 : déjà en pixels de l'image), un flot vers un autre instant (gain t).
// Soit, planes nul, un mouvement affine évalué au pixel (caméra) :
//   dx = affine[0] + affine[1] x + affine[2] y,  dy = affine[3] + affine[4] x + affine[5] y.
struct WarpFlow {
  const void* planes = nullptr;
  int height = 0;
  int width = 0;
  int pitch = 0;
  int channel = 0;
  int scale = 1;
  float gain = 1.0F;
  float affine[6] = {};  // NOLINT(modernize-avoid-c-arrays) : passé tel quel au noyau
};

struct WarpPlanesParams {
  const void* image = nullptr;  // channels plans FP16 height × width
  int channels = 0;             // 1 à 16
  int height = 0;
  int width = 0;
  // La fenêtre lisible de l'image (sans la bordure d'un tenseur rempli) ; vide : l'image entière.
  int window_left = 0;
  int window_top = 0;
  int window_width = 0;
  int window_height = 0;
  WarpFlow flow;
  // Confiance (facultative) : un plan FP16 sur la grille du flot tensoriel (même taille, même échelle), lu
  // comme lui et borné à [0, 1]. Avec fallback (channels plans de la taille de l'image, par exemple l'image
  // non déplacée), la sortie est c · warp + (1 − c) · fallback au point lu ; confidence_out, s'il est donné,
  // reçoit c à la taille de la sortie.
  const void* confidence = nullptr;
  const void* fallback = nullptr;
  void* confidence_out = nullptr;
  int cubic = 0;   // 1 : Catmull-Rom borné (kernels::RifeWarp), sinon bilinéaire
  int reduce = 1;  // d : sortie (height / d) × (width / d), moyenne des 2 × 2 points d x + d/2 − 1 + {0, 1}
  void* out = nullptr;
  int out_pitch = 0;  // 0 : plans ; sinon canaux par pixel (au moins channels)
};

// cudaErrorInvalidValue, sans rien lancer : forme vide ou hors bornes (1 à 16 plans, d = 1 ou pair, sortie
// non vide, out_pitch ≥ channels), fenêtre hors de l'image, flot tensoriel sans grille ou dont dx, dy sortent
// du pas, confiance sur un flot affine.
cudaError_t launch_warp_planes(const WarpPlanesParams& params, cudaStream_t stream);

// --- Warp final et mélange ---
//
// Noyaux CUDA du warp arrière par flot et du mélange de deux images (kernels/spec/warp.h,
// référence kernels/ref/warp.cpp) : le mouvement sorti par la variante « mouvement » de RIFE
// (flot 1 × 4, masque 1 × 1, plans remplis de rife_geometry, fenêtre de l'image dedans) déforme
// deux images RGB FP16 de la taille de sortie, égale ou plus grande que la fenêtre (mouvement
// estimé à 720p, images à 1080p).

struct WarpBlendParams {
  const void* a = nullptr;  // 1 × 3 × height × width, FP16
  const void* b = nullptr;
  int width = 0;
  int height = 0;
  const void* flow = nullptr;  // 1 × 4 × plane_height × plane_width, FP16 (f0x, f0y, f1x, f1y)
  const void* mask = nullptr;  // 1 × 1 × plane_height × plane_width, FP16
  int plane_width = 0;
  int plane_height = 0;
  int window_x = 0;  // l'image dans les plans du mouvement
  int window_y = 0;
  int window_width = 0;
  int window_height = 0;
  float time = 0.5F;         // instant de la sortie
  bool cubic = false;        // images lues en Catmull-Rom (kernels::RifeWarp), sinon en bilinéaire
  bool from_middle = false;  // mouvement estimé au milieu, sortie à time (loi de mélange ajustée)
  // L'instant du flot lu, que suit le mouvement d'ensemble (kernels/spec/warp_pan.h) : 0,5 (le milieu), ou
  // time quand le flot est celui de time hors from_middle (DistilDRBA, RIFE direct). Calculé par l'hôte : le
  // noyau filtré en Catmull-Rom tient alors ses registres sans déborder (sm_120, --warn-on-spills).
  float pan_time = 0.5F;
  // Garder les poses (kernels/spec/poses.h, avec from_middle) : l'instant de chaque pixel réglé
  // d'après le mouvement de la paire précédente, mêmes plans et même fenêtre que flow ;
  // previous_flow nul : la paire précédente était tenue.
  bool keep_poses = false;
  // Mouvement d'ensemble (kernels/spec/warp_pan.h) : l'estimation de la paire (dx, dy, sûre), écrite par
  // launch_pan_global sur la même file ; nul : flot de RIFE tel quel. Ignoré quand keep_poses.
  const float* pan = nullptr;
  const void* previous_flow = nullptr;
  // Non nul avec keep_poses : l'instant réglé de chaque point du mouvement (window_width × window_height,
  // float), calculé une fois par launch_pose_field à la résolution du flot, que le warp lit en bilinéaire au
  // lieu de refaire pose_time_at à chaque pixel de la sortie (essai « instant des poses au flot »,
  // kTrialPoseField). Change l'image : l'instant est interpolé entre les points du flot.
  const float* pose_field = nullptr;
  void* out = nullptr;  // 1 × 3 × height × width, FP16
  // Non nul : la sortie va dans ce slot RGBA16 UNORM du ring (width × height), au code que
  // write_rgba16 écrirait de out, et out n'est pas écrit.
  RingSurface surface{};  // emplacement de l'anneau (ring_surface.h) ; object 0 : aucun
};

cudaError_t launch_warp_blend(const WarpBlendParams& params, cudaStream_t stream);
// L'instant réglé des poses à chaque point de la fenêtre du mouvement (pose_field de params, ignoré ici),
// dans out (window_width × window_height float). params.keep_poses et from_middle attendus.
cudaError_t launch_pose_field(const WarpBlendParams& params, float* out, cudaStream_t stream);
// Ces deux lanceurs partagent la même file. Le tampon intercalé est aligné sur 8 octets.
cudaError_t launch_pack_warp_rgb(const void* src, void* dst, std::size_t pixels, cudaStream_t stream);
cudaError_t launch_warp_blend_packed(const WarpBlendParams& params, cudaStream_t stream);

// Mouvement d'ensemble de la paire (a et b de params, kernels/spec/warp_pan.h) dans out[0..2] : dx, dy et
// 1 si l'estimation est sûre, 0 sinon. Un seul bloc ; pan de params n'est pas lu.
cudaError_t launch_pan_global(const WarpBlendParams& params, float* out, cudaStream_t stream);

// Plus grand |déplacement| des 4 plans de flot dans la fenêtre, en pixels de la fenêtre, écrit en
// bits de float dans *result (remis à zéro par l'appelant ; les valeurs positives se comparent
// comme des entiers).
struct FlowMaxParams {
  const void* flow = nullptr;
  int plane_width = 0;
  int plane_height = 0;
  int window_x = 0;
  int window_y = 0;
  int window_width = 0;
  int window_height = 0;
  unsigned int* result = nullptr;
};

cudaError_t launch_flow_max(const FlowMaxParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
