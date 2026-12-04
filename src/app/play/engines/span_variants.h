// Les variantes du SPAN que préparent les noyaux natifs, dans le dossier « modeles » des données du lecteur :
// « <nom>-<infixe><16 premiers chiffres du SHA-256 du modèle>.span8 » (un paquet de poids, pas un ONNX).
//
// - « -fp16c- » et « -fp32n- » : le SPAN natif en FP16, à sommes f16 ou f32 (cran Qualité), tiré de l'ONNX
//   sans calibration ni reçu ;
// - « -fp8c- » (cran Performance, RTX 40) : le SPAN entier en FP8 (docs/moteurs.md), dérivé et jugé contre
//   le modèle d'origine sur les images de validation ; son reçu « .toml » doit passer les garde-fous
//   ci-dessous. Si son chargement est refusé (autre GPU, taille que les noyaux ne prennent pas, erreur CUDA),
//   la chaîne passe au FP16.
//
// Les variantes ONNX de TensorRT (« -int8- », « -fp8- » par Q/DQ, « -fp32- ») sont retirées (ADR 0018) :
// un ancien fichier du dossier n'est plus lu.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chain/plan/precision.h"
#include "core/types.h"

namespace kirari::media {
struct TrackInfo;
}

namespace kirari::app::play {

inline constexpr double kSpanMinPsnrMeanDb = 42.0;
inline constexpr double kSpanMinPsnrWorstDb = 38.0;
inline constexpr double kSpanMinSsimWorst = 0.985;

// Fp16Cutlass (le nom est resté de l'ancien chemin CUTLASS) : le SPAN entier en FP16 par les noyaux natifs
// (docs/moteurs.md), paquet « -fp16c- » en « .span8 » tiré de l'ONNX (drapeau fp16 du paquet), sans
// calibration, ni porte, ni reçu : il ne quantifie rien. Fp32Native : le même à sommes f32 (drapeau acc32),
// paquet « -fp32n- », le cran Qualité.
enum class SpanVariantKind : std::uint8_t { Fp8Cutlass, Fp16Cutlass, Fp32Native };

struct SpanVariant {  // une variante quantifiée ou recalculée du SPAN, quel que soit son kind
  SpanVariantKind kind = SpanVariantKind::Fp16Cutlass;
  std::filesystem::path onnx;
  double psnr_mean_db = 0.0;
  double psnr_worst_db = 0.0;
  double ssim_worst = 0.0;
  bool receipt_v2 = false;  // FP8 CUTLASS : reçu kirari-span-fp8c-v2 (seul à servir l'Auto, étape 3.7b)
};

struct SpanVariantLookup {
  std::optional<SpanVariant> variant;
  std::string note;  // pour le journal : la variante prise, ou pourquoi pas ; vide sans reçu
  // FP8 CUTLASS avec contexte : reçu v2 de cet appareil et de ces noyaux, mais pas encore jugé à cette taille
  // (« 1280x720 ») ; une validation seule la tranche (span_derive.h, validate_span_size).
  std::string unvalidated_size;
  // FP8 CUTLASS : à refaire, pas refusé pour de bon (reçu d'une autre carte ou d'autres noyaux, ou refus
  // d'une porte plus ancienne que gpu::span_fp8::kGateVersion) ; la préparation le refait.
  bool stale = false;
  // FP8 CUTLASS : le paquet valable pour cet appareil et ces noyaux, mais pas jugé (ou refusé) à cette
  // taille. Le bench seul le joue (pour le temps de calcul, jamais pour l'image), sans valider sur son clip.
  std::optional<SpanVariant> unjudged;
};

// Ce que le moteur sait calculer, pour l'ordre des variantes (BackendCaps).
struct SpanVariantCaps {
  bool cutlass = false;   // span_fp8_cutlass
  bool native16 = false;  // span_fp16_cutlass (sauf --no-span-native) et un SPAN d'AnimeJaNai : SPAN natif
};

// Les variantes de SPAN à essayer, dans l'ordre, pour un cran : Performance le SPAN FP8 ; Équilibre aucune
// (le FP16 livré, A49-07) ; Qualité le SPAN natif à sommes f32. Avec native16, chaque cran finit sur le FP16
// natif.
std::vector<SpanVariantKind> span_variant_order(PrecisionTier tier, const SpanVariantCaps& caps);

// Une source HDR (PQ, HLG, BT.2020 : media::is_hdr) : le SPAN FP8 CUTLASS n'y est jamais pris. Sa porte ne
// juge que des images SDR 8 bits (media/stills.h refuse les autres), et ses échelles n'ont jamais vu ces
// valeurs (C02-04) : la chaîne garde le FP16, sans préparer.
bool hdr_source(const media::TrackInfo& video);

// Les listes de tailles d'un reçu v2 et son texte (validation seule, étape 3.7b). Refus FileUnreadable.
struct ReceiptSizes {
  std::string text;
  std::vector<std::string> validated;
  std::vector<std::string> refused;
};
std::expected<ReceiptSizes, Refusal> read_receipt_sizes(const std::filesystem::path& receipt);
// Les refus de taille notés aussi sous la porte qui les a pris (« refused_sizes_gate3 ») : un refus de
// refused_sizes que la porte d'aujourd'hui n'a pas noté (lecteur plus ancien, porte d'avant) se revalide.
std::string gate_refusals_key();
std::string with_gate_refusals(std::string_view receipt, const std::vector<std::string>& refused);

// Ce que la chaîne sait du SPAN FP8 CUTLASS au chargement (étape 3.7b) : BackendCaps::gpu_arch et
// span_fp8_kernels, et la taille de travail. Un reçu v2 d'une autre architecture ou d'autres noyaux est
// refusé ; une taille qu'il n'a pas jugée rend unvalidated_size au lieu de la variante.
struct SpanFp8Context {
  std::string gpu_arch;
  int kernels_version = 0;
  int width = 0;
  int height = 0;
};

// Le paquet du SPAN natif de span dans dir (kind : Fp16Cutlass, ou Fp32Native pour les sommes f32), écrit
// depuis l'ONNX s'il manque ou ne se lit plus (écriture atomique). ArtCNN (span_fp8_cutlass_model faux) :
// en Fp16Cutlass seulement, la copie « .artcnn » de l'ONNX que le backend calcule par ses noyaux
// (nets/artcnn). Refus : ONNX illisible, disque, Fp32Native pour ArtCNN.
std::expected<SpanVariant, Refusal> native_variant(SpanVariantKind kind, const std::filesystem::path& span,
                                                   const std::filesystem::path& dir);

// La variante de span dans dir, si son reçu la laisse passer.
SpanVariantLookup find_span_variant(SpanVariantKind kind, const std::filesystem::path& span,
                                    const std::filesystem::path& dir, const SpanFp8Context* fp8 = nullptr);

// Le paquet « .span8 » des noyaux CUTLASS ne sait que les SPAN d'AnimeJaNai (gpu/span_fp8/onnx_weights.h) :
// ArtCNN (P6.7), enveloppé en RGB, n'en est pas un, et sa préparation serait refusée après coup. Lu au nom du
// fichier, comme le catalogue (model_choice.h) ; un autre graphe passé par --model reste offert et la
// préparation dit pourquoi elle le refuse.
bool span_fp8_cutlass_model(const std::filesystem::path& span);

// Les crans de SPAN offerts. cutlass_engine : le moteur sait le SPAN entier en FP8, le cran Performance est
// offert même sans paquet (le lecteur le prépare, span_auto.h), b5f48 compris, mais pas pour ArtCNN
// (span_fp8_cutlass_model). native_engine : il sait le SPAN natif (BackendCaps::span_fp16_cutlass) : le cran
// Qualité est offert, aux mêmes modèles.
TierSupport span_tiers(const std::filesystem::path& span, bool cutlass_engine = false,
                       bool native_engine = false);

// Le fichier de la variante de span qui a ce SHA-256 (celui du modèle) : dir/<nom>-<infixe><16
// chiffres>.<extension>, « .onnx » ou « .span8 ». Son reçu est le même nom en « .toml ».
std::filesystem::path span_variant_path(SpanVariantKind kind, const std::filesystem::path& span,
                                        const std::filesystem::path& dir, std::string_view sha256);

// « FP8 CUTLASS », « FP16 native », « FP32 native » : pour les libellés de la chaîne.
std::string_view variant_text(SpanVariantKind kind);

// « 2x_…_Performance.onnx » pour « 2x_…_Performance-fp8c-0123456789abcdef.span8 » (ou -fp16c-, -fp32n-) ;
// rien pour un autre nom. Les badges du cache nomment ainsi le
// modèle d'origine. kind rend la variante reconnue.
std::optional<std::string> span_variant_source(const std::string& file, SpanVariantKind* kind = nullptr);

}  // namespace kirari::app::play
