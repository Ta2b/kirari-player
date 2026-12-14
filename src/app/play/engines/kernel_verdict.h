// Le verdict des noyaux CUDA natifs (ADR 0018, « Verdict ») : un réseau chargé sous CUDA passe une image
// entière à la taille de lecture, et sa sortie se compare à celle du même modèle sous Vulkan en mode
// référence (gpu::kReferenceKernels : le direct de chaque couche, sommes en float). Un noyau cassé (mauvais
// indice, mauvaise disposition) tombe bien sous le seuil ; l'écart de précision du FP16 reste au-dessus. Le
// verdict se garde sous la clé carte × pilote × module × modèle × forme (kernel-verdicts.tsv).
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "kernels/image.h"

namespace kirari::app::play {

// Sous ce PSNR (crête 1,0, sur les trois plans), la sortie n'est plus celle du réseau : un noyau faux. Le
// FP16 natif mesure bien au-dessus contre le calcul en float (plus de 40 dB attendus : déduit, à mesurer sur
// la carte).
inline constexpr double kKernelVerdictMinDb = 30.0;
// Le même jugement tuile par tuile : un PSNR global se dilue sur une image 4K (une tuile 128 × 128 fausse y
// garde 33 dB, une ligne de jointure fausse 39 dB). Une tuile de 64 × 64 sous 25 dB (écart quadratique de
// 0,056) n'est plus un écart de FP16, qui reste vers 40 dB et au-delà sur une tuile de traits.
inline constexpr double kKernelVerdictTileMinDb = 25.0;
inline constexpr int kKernelVerdictTile = 64;

// L'image du verdict : aplats, traits sombres d'un pixel, dégradé et bruit fin, comme une image d'anime ;
// la même à chaque appel pour une taille donnée.
kernels::RgbImage verdict_image(int width, int height);

// PSNR de b contre a (crête 1,0) ; infini si égales. Tailles différentes : 0.
double verdict_psnr(const kernels::RgbImage& a, const kernels::RgbImage& b);
// Le plus bas PSNR des tuiles de tile × tile pixels (celles du bord, plus petites, comptent aussi).
double verdict_worst_tile_psnr(const kernels::RgbImage& a, const kernels::RgbImage& b,
                               int tile = kKernelVerdictTile);

// Les octets d'un tenseur NCHW (lot 1) de l'image, en F16 ou F32 ; et l'inverse.
std::vector<std::byte> tensor_bytes(const kernels::RgbImage& image, gpu::TensorType type);
kernels::RgbImage image_from_bytes(std::span<const std::byte> bytes, int width, int height,
                                   gpu::TensorType type);

// Ce qui identifie un verdict : changer de carte, de pilote, de module, de modèle, de variante native ou de
// bits d'essai (certains changent de noyau : Winograd, rejet du L2, précision stricte) le refait.
struct KernelVerdictKey {
  std::string card;
  std::string driver;
  std::filesystem::path module;  // la bibliothèque du backend CUDA (taille et date entrent dans la clé)
  std::filesystem::path model;   // le modèle (taille et date aussi)
  int width = 0;
  int height = 0;
  int variant = 0;  // SpanVariantKind de la variante native, -1 sans variante
  // gpu::BackendInit::trials. Ceux de l'interpolation (warp de RIFE, GMFSS) ne touchent pas aux noyaux de
  // SPAN : la clé les ignore, sans quoi changer de moteur d'interpolation ou de facteur rejouait le verdict.
  std::uint32_t trials = 0;
};

// La clé en une ligne, sans tabulation.
std::string verdict_key_text(const KernelVerdictKey& key);

struct KernelVerdictRecord {
  bool passed = false;
  double psnr_db = 0.0;
};

// Le verdict gardé dans file pour key ; rien s'il manque ou si le fichier ne se lit pas.
std::optional<KernelVerdictRecord> cached_verdict(const std::filesystem::path& file,
                                                  const KernelVerdictKey& key);
// Garde le verdict (remplace la ligne de la même clé ; écriture atomique).
std::expected<void, Refusal> keep_verdict(const std::filesystem::path& file, const KernelVerdictKey& key,
                                          KernelVerdictRecord record);

// Passe input dans engine (une entrée, une sortie de out_width × out_height, tenseurs de type) sur backend,
// et rend la sortie. Refus : allocation, copie, enqueue, ou un backend sans copies hôte.
std::expected<kernels::RgbImage, Refusal> run_for_verdict(gpu::Backend& backend, gpu::Engine& engine,
                                                          const kernels::RgbImage& input, int out_width,
                                                          int out_height, gpu::TensorType type);

}  // namespace kirari::app::play
