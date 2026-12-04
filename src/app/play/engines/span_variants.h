// Les variantes du SPAN : « <nom>-<infixe><16 premiers chiffres du SHA-256 du modèle>.<extension> ».
// - « -fp16c- » et « -fp32n- » (« .span8 », un paquet de poids) : le SPAN natif en FP16, à sommes f16 ou f32
//   (cran Qualité), que le lecteur tire de l'ONNX dans le dossier « modeles » de ses données, sans
//   calibration ni reçu ;
// - « -int8- » (« .onnx », Q/DQ INT8 que lower/onnx_int8.h plie) : le cran Performance, sous Vulkan
//   seulement (noyaux dot4 et tuiles INT8). Fabriqué hors du lecteur (tools/span/quantize_span.py), livré à
//   côté du SPAN ou posé dans « modeles ». Une option de vitesse, sans porte de qualité ni mesure : le nom
//   porte le SHA-256 du SPAN source, que le lecteur vérifie ; Équilibre reste le FP16.
//
// Retirés : le FP8 (« -fp8c- » natif, « -fp8- » par Q/DQ) et le FP32 de TensorRT (« -fp32- ») ; un ancien
// fichier n'est plus lu (docs/decisions.md).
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
// Int8 : l'ONNX à Q/DQ INT8 (« -int8- »), cran Performance sous Vulkan.
enum class SpanVariantKind : std::uint8_t { Fp16Native, Fp32Native, Int8 };

struct SpanVariant {
  SpanVariantKind kind = SpanVariantKind::Fp16Native;
  std::filesystem::path onnx;  // le paquet « .span8 », ou l'ONNX INT8
};

// Ce que le moteur sait calculer, pour l'ordre des variantes (BackendCaps).
struct SpanVariantCaps {
  bool native16 = false;  // span_fp16_cutlass (sauf --no-span-native) et un SPAN d'AnimeJaNai : SPAN natif
  bool int8 = false;      // le moteur Vulkan et ses noyaux INT8 (BackendCaps::int8)
};

// Les variantes de SPAN à essayer, dans l'ordre, pour un cran : Performance l'INT8 si int8, Qualité le SPAN
// natif à sommes f32, puis chaque cran le FP16 natif ; rien d'autre (le SPAN livré, A49-07).
std::vector<SpanVariantKind> span_variant_order(PrecisionTier tier, const SpanVariantCaps& caps);

// Le paquet du SPAN natif de span dans dir (kind : Fp16Native, ou Fp32Native pour les sommes f32), écrit
// depuis l'ONNX s'il manque ou ne se lit plus (écriture atomique). ArtCNN (span_native_model faux) : en
// Fp16Native seulement, la copie « .artcnn » de l'ONNX que le backend calcule par ses noyaux
// (nets/artcnn). Refus : ONNX illisible, disque, Fp32Native pour ArtCNN.
std::expected<SpanVariant, Refusal> native_variant(SpanVariantKind kind, const std::filesystem::path& span,
                                                   const std::filesystem::path& dir);

// Le paquet « .span8 » des noyaux natifs ne sait que les SPAN d'AnimeJaNai (gpu/span_fp8/onnx_weights.h) :
// ArtCNN (P6.7), enveloppé en RGB, n'en est pas un. Lu au nom du fichier, comme le catalogue
// (model_choice.h).
bool span_native_model(const std::filesystem::path& span);

// Le SPAN INT8 de span : « <nom>-int8-<16 chiffres>.onnx » à côté de span, sinon dans dir, dont le nom porte
// le SHA-256 de span. Refus FileUnreadable : aucun fichier, ou un fichier d'un autre SPAN (SHA différent).
std::expected<SpanVariant, Refusal> int8_variant(const std::filesystem::path& span,
                                                 const std::filesystem::path& dir);

// Un fichier « <nom>-int8-*.onnx » de span, à côté de lui ou dans dir, sans lire ni hacher le modèle : pour
// le menu, que la chaîne vérifie au chargement (int8_variant).
bool int8_variant_present(const std::filesystem::path& span, const std::filesystem::path& dir);

// Ce que le poste sait calculer pour les crans de SPAN : native_engine, le SPAN natif
// (BackendCaps::span_fp16_cutlass) ; int8_engine, le moteur Vulkan ; int8_dir, le dossier « modeles ».
struct TierEngine {
  bool native = false;
  bool int8 = false;
  std::filesystem::path int8_dir;
};

// Les crans de SPAN offerts : Qualité au SPAN natif, sauf à ArtCNN (span_native_model) ; Performance sous
// Vulkan quand le SPAN INT8 est là (int8_variant_present).
TierSupport span_tiers(const std::filesystem::path& span, const TierEngine& engine = {});

// Le fichier de la variante de span qui a ce SHA-256 (celui du modèle) : dir/<nom>-<infixe><16
// chiffres>.span8 (.onnx pour l'INT8).
std::filesystem::path span_variant_path(SpanVariantKind kind, const std::filesystem::path& span,
                                        const std::filesystem::path& dir, std::string_view sha256);

// « FP16 native », « FP32 native », « INT8 » : pour les libellés de la chaîne.
std::string_view variant_text(SpanVariantKind kind);

// « 2x_…_Performance.onnx » pour « 2x_…_Performance-fp16c-0123456789abcdef.span8 » (ou -fp32n-, et
// -int8- en « .onnx ») ; rien pour un autre nom. Les badges du cache nomment ainsi le modèle d'origine.
// kind rend la variante reconnue.
std::optional<std::string> span_variant_source(const std::string& file, SpanVariantKind* kind = nullptr);

}  // namespace kirari::app::play
