// Les variantes du SPAN que préparent les noyaux natifs, dans le dossier « modeles » des données du lecteur :
// « <nom>-<infixe><16 premiers chiffres du SHA-256 du modèle>.span8 » (un paquet de poids, pas un ONNX) :
// « -fp16c- » et « -fp32n- », le SPAN natif en FP16, à sommes f16 ou f32 (cran Qualité), tiré de l'ONNX
// sans calibration ni reçu.
//
// Les variantes quantifiées sont retirées : celles de TensorRT (« -int8- », « -fp8- » par Q/DQ, « -fp32- »,
// ADR 0018) et le SPAN FP8 natif « -fp8c- » (mesuré 1,14 fois plus rapide sur le b8f64, 1,9 fois plus lent
// sur le b5f48, 17 à 20 dB de fidélité perdus : docs/decisions.md). Un ancien fichier du dossier n'est plus
// lu.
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

namespace kirari::app::play {

// Fp16Native : le SPAN entier en FP16 par les noyaux natifs (docs/moteurs.md), paquet « -fp16c- » en
// « .span8 » tiré de l'ONNX (drapeau fp16 du paquet), sans calibration, ni porte, ni reçu : il ne quantifie
// rien. Fp32Native : le même à sommes f32 (drapeau acc32), paquet « -fp32n- », le cran Qualité.
enum class SpanVariantKind : std::uint8_t { Fp16Native, Fp32Native };

struct SpanVariant {
  SpanVariantKind kind = SpanVariantKind::Fp16Native;
  std::filesystem::path onnx;  // le paquet « .span8 »
};

// Ce que le moteur sait calculer, pour l'ordre des variantes (BackendCaps).
struct SpanVariantCaps {
  bool native16 = false;  // span_fp16_cutlass (sauf --no-span-native) et un SPAN d'AnimeJaNai : SPAN natif
};

// Les variantes de SPAN à essayer, dans l'ordre, pour un cran : Qualité le SPAN natif à sommes f32, puis
// chaque cran le FP16 natif ; rien sans native16 (le SPAN livré, A49-07).
std::vector<SpanVariantKind> span_variant_order(PrecisionTier tier, const SpanVariantCaps& caps);

// Le paquet du SPAN natif de span dans dir (kind : Fp16Native, ou Fp32Native pour les sommes f32), écrit
// depuis l'ONNX s'il manque ou ne se lit plus (écriture atomique). Refus : modèle qui n'est pas un SPAN
// d'AnimeJaNai, ONNX illisible, disque.
std::expected<SpanVariant, Refusal> native_variant(SpanVariantKind kind, const std::filesystem::path& span,
                                                   const std::filesystem::path& dir);

// Le paquet « .span8 » des noyaux natifs ne sait que les SPAN d'AnimeJaNai (gpu/span_fp8/onnx_weights.h) :
// ArtCNN (P6.7), enveloppé en RGB, n'en est pas un. Lu au nom du fichier, comme le catalogue
// (model_choice.h).
bool span_native_model(const std::filesystem::path& span);

// Les crans de SPAN offerts. native_engine : le moteur sait le SPAN natif (BackendCaps::span_fp16_cutlass) :
// le cran Qualité est offert, sauf à ArtCNN (span_native_model).
TierSupport span_tiers(const std::filesystem::path& span, bool native_engine = false);

// Le fichier de la variante de span qui a ce SHA-256 (celui du modèle) : dir/<nom>-<infixe><16
// chiffres>.span8.
std::filesystem::path span_variant_path(SpanVariantKind kind, const std::filesystem::path& span,
                                        const std::filesystem::path& dir, std::string_view sha256);

// « FP16 native », « FP32 native » : pour les libellés de la chaîne.
std::string_view variant_text(SpanVariantKind kind);

// « 2x_…_Performance.onnx » pour « 2x_…_Performance-fp16c-0123456789abcdef.span8 » (ou -fp32n-) ;
// rien pour un autre nom. Les badges du cache nomment ainsi le modèle d'origine. kind rend la variante
// reconnue.
std::optional<std::string> span_variant_source(const std::string& file, SpanVariantKind* kind = nullptr);

}  // namespace kirari::app::play
