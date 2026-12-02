// Le plan des convolutions natives, commun à RIFE, DistilDRBA, TemporalFix et GMFSS : les façons de lancer
// une couche (Kind), la forme qu'un réglage choisit pour chacune (Config), le noyau de chaque forme
// (kernels/conv/pick.cu) et le rangement des poids en FP16 (kernels/conv/weights.cu). Les prologues et
// épilogues propres à un réseau (la colle et la fin de RIFE) restent dans leur réseau (nets/rife/plan.h).
// Espace de noms rife_native : historique, gardé pour ne pas toucher soixante fichiers à la fois. Lu par
// nvcc seulement (C++20).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <span>
#include <vector>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/stream.h"
#include "gpu/nvidia/kernels/conv/sums.h"

namespace kirari::gpu::cuda::rife_native {

// Les façons de lancer une couche.
enum class Kind : std::uint8_t {
  kSame,     // 3 × 3, pas 1
  kHalf,     // 3 × 3, pas 2
  kImage,    // 3 × 3, pas 2, depuis les trois plans d'une image (première couche de l'encodeur)
  kPhase,    // transposée 4 × 4 de pas 2, une phase par blockIdx.z, sortie par pixel
  kPlanes4,  // transposée de l'encodeur, 3 × 3 aux 16 sorties phase · 4 + c, sortie en quatre plans
  kShuffle,  // GMFSS natif (nets/gmfss/plan.cuh) : 3 × 3 de pas 1 suivie du PixelShuffle(2), par phases
};

// La forme d'une couche : tranche des canaux d'entrée (kc), tuile des canaux de sortie (ct), lignes par
// warp (rows : la tuile de pixels fait 4 · rows lignes sur 32 colonnes), parts de K (ksplit), poids de toute
// la prise suivante chargés pendant la prise courante (ahead), au prix d'un second jeu de registres. bands :
// la forme en flux (kernels/conv/stream.cuh), bands bandes au plus par bloc ; 0, la tuile de conv_kernel.
struct Config {
  int kc = 16;
  int ct = 16;
  int rows = 2;
  int ksplit = 1;
  bool ahead = false;
  int bands = 0;
  bool compact_encoder = false;
  bool resident_residual = false;
};

constexpr int kernel_size(Kind kind) {
  return kind == Kind::kPhase ? 2 : 3;
}
constexpr int stride_of(Kind kind) {
  return kind == Kind::kHalf || kind == Kind::kImage ? 2 : 1;
}

using Launch = void (*)(dim3 grid, int smem, cudaStream_t stream, const Params& p);

// Ce qui borne les formes d'une couche : canaux d'entrée et de sortie (complétés à 16), grille de sortie,
// phases (4 pour une transposée de bloc).
struct Extent {
  int cin = 16;
  int cout = 16;
  int oh = 0;
  int ow = 0;
  int phases = 1;
};

// Le noyau de cette forme, ou nul s'il n'existe pas : tuile de 64 colonnes hors sommes f16 (ses 128
// registres d'accumulateurs f32 débordent), une ligne par warp en f32 ou en pas 2 (non construits), poids à
// l'avance seulement en pas 1 (kSame), tranche de 32 ou 64, hors f32 : les ResConv des blocs, où les poids
// d'une couche large viennent du L2.
Launch pick_for(RifeNativeSums sums, Kind kind, int kc, int ct, int rows, bool ahead = false);
// ResConv K32 et C32 : une ligne par warp en sommes FP16, deux en sommes FP32.
// Voir can_reside pour l'interface.
Launch pick_resident_residual(RifeNativeSums sums);
// Formes exactes de l'encodeur : RGB sans rembourrage en mémoire partagée, transposée sans prises nulles.
Launch pick_compact_encoder(RifeNativeSums sums, Kind kind, const Config& cfg);
// Les trois premières convolutions du GridNet peuvent lire les plans de groupes de huit canaux.
Launch pick_blocked8(RifeNativeSums sums, const Config& cfg);
// Les formes à essayer au réglage : toute tranche, tuile, hauteur et avance qu'un noyau fait, chacune sans
// découpe de K, et découpée assez pour deux vagues sur sms multiprocesseurs quand sa grille en fait moins
// (les blocs grossiers, 30 × 17 pixels au 1/32 de 1080p), au plus une part par prise et tranche. Ni
// l'encodeur ni une couche lue dans l'image ne découpent K : pleine taille, leur grille remplit déjà la
// carte.
std::vector<Config> configs(RifeNativeSums sums, Kind kind, const Extent& extent, int sms);
// La forme en flux (Config::bands > 0) : son noyau, ou nul s'il n'existe pas (3 × 3 de pas 1, tranche de 64
// et une ligne par warp ; tuile de 64 en sommes f16, de 32 en f16 ou mixtes) ; ses formes à essayer, quand
// toute l'entrée tient en une tranche (bandes par bloc : conv_stream::band_counts). Le GMFSS natif et les
// ResConv 64 du RIFE natif les ajoutent à celles de configs.
Launch pick_stream(RifeNativeSums sums, Kind kind, const Config& cfg);
std::vector<Config> stream_configs(RifeNativeSums sums, Kind kind, const Extent& extent, int sms);
const char* sums_name(RifeNativeSums sums);
// La fin d'une couche à K découpé (reduce_kernel), width : canaux de la grille z.
void launch_reduce(bool phase, int width, cudaStream_t stream, const Params& p);

// Les poids d'une couche en FP16, [phase][cout][prise][cin] (cout et cin complétés à 16 par des zéros), le
// bêta d'un résiduel replié (w · s, b · s), et ses biais [phase][cout]. Une seule phase hors transposée de
// bloc ; la transposée de l'encodeur en 16 sorties phase · 4 + c sur 9 prises.
struct Dense {
  int phases = 1;
  int cout = 0;
  int taps = 9;
  int cin = 0;
  std::vector<__half> w;
  std::vector<float> bias;
};
Dense dense_weights(const RifeNativeConv& conv, Kind kind, int cin);
// Les poids rangés dans l'ordre des fragments B du mma pour une tuile de ct sorties : un paquet par phase et
// par tuile.
std::vector<std::uint32_t> packed_weights(const Dense& dense, int ct);
// Les poids d'une 3 × 3 de pas 1 (une phase, 9 prises) pour le Winograd F(2×2, 3×3) (kernels/conv/wino.cuh) :
// les 16 points U = G g Gᵀ à la place des prises, calculés en double et arrondis en FP16, biais gardés.
Dense wino_dense(const Dense& dense);

}  // namespace kirari::gpu::cuda::rife_native
