// Sections : Noyaux de GMFSS ; Ordre du splat.
//
// Noyaux CUDA du softmax splatting de GMFSS Fortuna (kernels/spec/gmfss.h), entre les deux graphes :
// remise à zéro des sommes FP32, addition bilinéaire par atomicAdd, puis normalisation vers le FP16 que lit
// le graphe « fusion ». Le portage de softsplat.py (CuPy). Les splats d'un instant passent en un seul lot :
// un memset, une addition et une normalisation pour tous, au lieu de trois lancements par splat qui
// s'attendent l'un l'autre ; la normalisation remplit aussi l'instant de la fusion.

#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

// --- Noyaux de GMFSS ---

namespace kirari::gpu::cuda {

struct SoftSplatParams {
  const void* source = nullptr;  // 1 × channels × height × width, FP16
  const void* motion = nullptr;  // 1 × 3 × height × width, FP16 : fx, fy, z pour t = 1
  int width = 0;
  int height = 0;
  int channels = 0;
  float s = 0.5F;              // instant du côté, dans [0, 1]
  float* sums = nullptr;       // (channels + 1) plans FP32, le dernier pour les poids
  void* out = nullptr;         // 1 × channels × height × width, FP16
  int pairs = 0;               // rempli par launch_soft_splat_all : normalisation en half2
  int weight_planes = 0;       // 0 : les poids suivent channels plans ; sinon après weight_planes
  bool reuse_weights = false;  // le premier lot du même travail les a déjà accumulés
  int out_pitch = 0;           // 0 : plans ; > 0 : HWC ; < 0 : groupes C8, out pointe le début du côté
  int out_first = 0;           // C8 : canal de la première somme de cette étape dans le côté
};

inline constexpr int kMaxSplatJobs = 8;
inline constexpr int kMaxIndexedSplatChannels = 192;

// Un lot de splats : chacun ses tenseurs et ses sommes, toutes dans un même tampon que le lot remet à zéro
// d'un seul memset. fill, s'il n'est pas nul : fill_count éléments FP16 mis à fill_value par le lancement de
// la normalisation (l'instant t de la fusion).
struct SoftSplatBatch {
  SoftSplatParams jobs[kMaxSplatJobs];
  int count = 0;
  void* fill = nullptr;
  std::size_t fill_count = 0;
  float fill_value = 0.0F;
};

// Octets des sommes d'un splat.
std::size_t soft_splat_sums_bytes(int width, int height, int channels);

// Les trois étapes pour tous les travaux de batch (1 à kMaxSplatJobs, leurs sommes dans
// [sums, sums + sums_bytes[), enfilées sur stream. cudaErrorInvalidValue hors de ce nombre.
cudaError_t launch_soft_splat_all(SoftSplatBatch& batch, void* sums, std::size_t sums_bytes,
                                  cudaStream_t stream);

// Mémoire de l'index de contributions, par grille. Zéro pour les grilles hors du chemin indexé.
std::size_t indexed_splat_bytes(int width, int height);
// Chaque travail est terminé avant le suivant. Leurs sorties ne doivent recouvrir aucune de leurs entrées.
cudaError_t launch_indexed_splats(const SoftSplatBatch& batch, void* scratch, std::size_t bytes,
                                  cudaStream_t stream);

}  // namespace kirari::gpu::cuda

// --- Ordre du splat ---

// Taille d'un lot de plans de splat FP32, poids de normalisation inclus.

namespace kirari::gpu::cuda::gmfss_splat {

inline constexpr std::size_t kAlignment = 256;
inline constexpr std::size_t kChannelsPerPass = 4;  // les quatre plans en mémoire partagée de splat_all

constexpr std::size_t aligned_bytes(std::size_t bytes) {
  return (bytes + kAlignment - 1) / kAlignment * kAlignment;
}

// Nombre de canaux dans une étape, ou zéro si le cache ne peut même pas accueillir un passage complet.
// La dernière étape peut être incomplète, comme dans le splat ordinaire.
constexpr int stage_channels(std::size_t plane, int channels, std::size_t budget) {
  if (plane == 0 || channels <= 0) return 0;
  const std::size_t slots = (budget / kAlignment * kAlignment) / sizeof(float) / plane;
  if (slots <= 1) return 0;
  const std::size_t usable = slots - 1;
  if (static_cast<std::size_t>(channels) <= usable) return channels;
  return static_cast<int>(usable / kChannelsPerPass * kChannelsPerPass);
}

}  // namespace kirari::gpu::cuda::gmfss_splat
