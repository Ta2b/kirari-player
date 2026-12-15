// Noyaux CUDA de DistilDRBA fusionné (kernels/spec/drba_fused.h) : tout ce que le réseau fait hors
// convolution, entre ses quatre blocs de convolution natifs.
//   pre   : réductions d'images 2 × 2 (Resize d'échelle 1/s, demi-pixel, linéaire = moyenne exacte de deux
//           lignes et deux colonnes) vers X_2, X_1, X_0, et plans du temps de X_0, X_1, X_2 ;
//   post  : réductions 2 × 2 des trois encodages (sortie de l'encodeur, dans X_2) vers X_1 et X_0 ;
//   glue  : X_1 puis X_2 : sortie du bloc précédent agrandie ×2 (DepthToSpace, Resize), flot, grilles,
//           GridSample des images et des encodages, masque et attributs ;
//   finish: sortie du bloc 2 agrandie ×t, flot, sigmoïde du masque, warps pleine résolution, mélange.
// Le côté choisi (image 0 ou 2 selon tau) est lu sur le périphérique (plan 6 de pair01) : il change à chaque
// image. Les arrondis FP16 du graphe (sorties des Resize, Mul, Add, Cast, Sigmoid) sont reproduits aux mêmes
// endroits ; les Resize et GridSample du graphe sont en FP32. La grille des GridSample l'est aussi, depuis la
// position en pixels : là, le fusionné suit le réseau d'origine et non le graphe FP16 livré (A03-18).
#pragma once

#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

// Les entrées X_0, X_1, X_2 (leurs 0-8 images réduites et plans du temps) à partir des paires.
struct DrbaPreParams {
  int height = 0;  // pleine résolution
  int width = 0;
  int reduce0 = 0;  // s_0, s_1, s_2 : les réductions d'entrée des trois blocs
  int reduce1 = 0;
  int reduce2 = 0;
  const void* pair01 = nullptr;  // 7 plans FP16
  const void* pair12 = nullptr;
  void* x0 = nullptr;
  void* x1 = nullptr;
  void* x2 = nullptr;
  bool times_only = false;   // les plans du temps seuls (D6 : mêmes images, autre instant)
  bool scalar_time = false;  // rife_time n'a réécrit que le premier demi-flottant ; glue prépare X1 et X2
  bool compact_x2 = false;   // X2 planaire contient 57 plans fixes et le temps au plan 57
};

// Les encodages réduits de X_1 (canaux 9-56, moyenne des pixels 2o, 2o+1) et de X_0 (4o+1, 4o+2) depuis la
// sortie de l'encodeur rangée dans X_2.
struct DrbaPostParams {
  int enc_height = 0;  // résolution de l'encodage (H / t)
  int enc_width = 0;
  const void* x2 = nullptr;
  void* x1 = nullptr;
  void* x0 = nullptr;
};

// L'entrée X_k (k = 1, 2) : canaux 57-94 (warps), 96-104 (masque, attributs), 105-108 (flot).
struct DrbaGlueParams {
  int height = 0;  // résolution de X_k
  int width = 0;
  const void* y = nullptr;  // sortie du bloc k-1 : 52 canaux à (height / 4) × (width / 4)
  const void* pair01 = nullptr;
  int full_height = 0;  // pleine résolution (le plan de tau de pair01)
  int full_width = 0;
  void* x = nullptr;
  void* packed_x2 = nullptr;  // HWC8 109 plans, 112 valeurs par pixel
  bool compact_time = false;  // le temps est lu dans le plan 57 du tampon compact
  bool scalar_time = false;   // le temps est lu directement dans pair01 puis dupliqué dans X_k
};

struct DrbaFinishParams {
  int height = 0;
  int width = 0;
  int upscale = 4;          // t : agrandissement de la sortie du bloc 2
  const void* y = nullptr;  // sortie du bloc 2 : 52 canaux à (height / 2t) × (width / 2t)
  const void* pair01 = nullptr;
  const void* pair12 = nullptr;
  void* out = nullptr;         // 3 plans ; nullptr : variante mouvement (flow et mask)
  void* flow = nullptr;        // variante mouvement : 4 plans, le flot pleine résolution du warp final
  void* mask = nullptr;        // 1 plan : le masque après sigmoïde, poids de l'image du centre
  int y_pitch = 0;             // HWC8 si non nul, NCHW autrement
  bool shared_resize = false;  // la tuile partagée du recalage final, mesurée à 1080p sur Ada
};

cudaError_t launch_drba_pre(const DrbaPreParams& params, cudaStream_t stream);
cudaError_t launch_drba_post(const DrbaPostParams& params, cudaStream_t stream);
cudaError_t launch_drba_glue(const DrbaGlueParams& params, cudaStream_t stream);
// Variante planaire B0 vers B1. L'appelant filtre Ada et le lanceur vérifie la forme.
cudaError_t launch_drba_glue_b1_interleaved(const DrbaGlueParams& params, cudaStream_t stream);
cudaError_t launch_drba_pack_x2(const void* x2, void* packed, int height, int width, cudaStream_t stream);
// Le chemin direct générique (toutes tailles) : des plans NCHW vers un rangement par pixel au pas pitch
// (canaux au-delà de channels à zéro ; pitch multiple de 8, adresses alignées sur 16 octets), et l'inverse.
cudaError_t launch_drba_planes_to_pixels(const void* planes, void* pixels, int channels, int pitch,
                                         int height, int width, cudaStream_t stream);
cudaError_t launch_drba_pixels_to_planes(const void* pixels, void* planes, int channels, int pitch,
                                         int height, int width, cudaStream_t stream);
cudaError_t launch_drba_finish(const DrbaFinishParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
