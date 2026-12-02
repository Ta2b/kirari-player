// Sections : Agrandissement convexe ; Corrélation globale ; Corrélation locale ; Changements d'échelle.
//
// Fin de GMFlow au quart : entrée de la tête de masque et agrandissement convexe ×4.

#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

// --- Agrandissement convexe ---

namespace kirari::gpu::cuda {

// features : [2][height*width][128] FP16. flow : [2][height*width][2] FP32, x puis y.
// packed : [2][height*width][144] FP16, les deux plans de flot puis les 128 traits et le rembourrage à zéro.
cudaError_t launch_gmflow_convex_input(cudaStream_t stream, const void* features, const float* flow,
                                       int height, int width, void* packed);

// mask : [2][height*width][9][4][4] FP16, 3×3 par lignes puis sous-pixel (y,x). flow : comme ci-dessus.
// output : [2][2][4*height][4*width] FP32 ; les sens 0→1 puis 1→0, et les plans x puis y.
// Le softmax est en FP32. Hors image, le flot d'un voisin vaut zéro mais son poids compte toujours.
cudaError_t launch_gmflow_convex(cudaStream_t stream, const void* mask, const float* flow, int height,
                                 int width, float* output);

}  // namespace kirari::gpu::cuda

// --- Corrélation globale ---

// Appariement et propagation globaux au huitième pour GMFlow natif (docs/gmflow-natif.md).

namespace kirari::gpu::cuda {

// Jetons FP16 [2][height × width][128] alignés sur 16 octets, en sortie du transformeur.
// Rend les deux sens : flux FP32 [2][height × width][2], x puis y, en pixels de cette grille.
cudaError_t launch_gmflow_global_match(cudaStream_t stream, const void* tokens, int height, int width,
                                       void* flow, bool prefetch = false);

// query et keys sont les projections FP16 des jetons du même sens, dans la même disposition.
// flow et out sont des flux FP32 dans la disposition de l'appariement, dans deux régions distinctes.
cudaError_t launch_gmflow_global_propagate(cudaStream_t stream, const void* query, const void* keys,
                                           const void* flow, int height, int width, void* out,
                                           bool prefetch = false);

}  // namespace kirari::gpu::cuda

// --- Corrélation locale ---

// Appariement local r=4 et propagation 3×3, au quart de GMFlow.

namespace kirari::gpu::cuda {

// Jetons [4][height × width][128] FP16 : les deux sources, puis les deux cibles déformées.
// Flot initial et sortie [2][height × width][2] FP32 xy, en pixels du quart. out peut être initial.
cudaError_t launch_gmflow_local_match(cudaStream_t stream, const void* tokens, const void* initial,
                                      int height, int width, void* out, bool reference_match = false);

// Projections query et keys [2][height × width][128] FP16. Les voisins hors image valent zéro
// mais participent au softmax. Les flots ont la même disposition que ci-dessus, régions distinctes.
cudaError_t launch_gmflow_local_propagate(cudaStream_t stream, const void* query, const void* keys,
                                          const void* flow, int height, int width, void* out);

}  // namespace kirari::gpu::cuda

// --- Changements d'échelle ---

// Entrées des deux échelles du transformeur de GMFlow, depuis les caractéristiques du squelette.

namespace kirari::gpu::cuda {

// Table FP16 des positions d'une fenêtre : hauteur / splits lignes de 64 canaux de y,
// suivies de largeur / splits lignes de 64 canaux de x. Taille nulle si la grille ne se découpe pas.
std::size_t gmflow_position_bytes(int height, int width, int splits);
cudaError_t launch_gmflow_position(cudaStream_t stream, int height, int width, int splits, void* table);

// Caractéristiques et jetons [2][height × width][128] FP16. La table correspond à cette grille.
// Avec decimate, les caractéristiques au quart sont deux fois plus larges et hautes que les jetons.
cudaError_t launch_gmflow_eighth_input(cudaStream_t stream, const void* features, const void* positions,
                                       int height, int width, int splits, void* tokens, bool decimate = false,
                                       bool swapped = false);

// height × width : grille au quart (double de celle du flot grossier). Les deux flots xy FP32
// agrandis ×2 avec align_corners sont écrits dans quarter_flow, dans l'ordre 0→1, 1→0.
// tokens porte 4 images [source 0, source 1, cible 1 déformée, cible 0 déformée] FP16,
// positions comprises. Les régions sont distinctes et les tenseurs FP16 alignés sur 16 octets.
// Si swapped est vrai, les deux images de features sont stockées dans l'ordre inverse.
cudaError_t launch_gmflow_quarter_input(cudaStream_t stream, const void* features, const void* coarse_flow,
                                        const void* positions, int height, int width, int splits,
                                        void* tokens, void* quarter_flow, bool swapped = false);

}  // namespace kirari::gpu::cuda
