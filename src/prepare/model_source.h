// Le modèle tel que les backends le lisent, vérifié contre son ModelSpec.
//
// Rien n'est corrigé : un hachage, une entrée ou une forme qui ne correspondent pas sont refusés.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "prepare/onnx_scan.h"

namespace kirari::prepare {

// Plus grand ONNX lu : 2 Gio, la limite d'un message protobuf. Au-delà, les
// poids sont forcément externes.
inline constexpr std::uintmax_t kMaxOnnxBytes = std::uintmax_t{2} << 30U;

// Une autre entrée libre du graphe (ModelSource::twins) : les formes de l'entrée nommée, ses canaux à elle
// (les traits gardés de la stabilisation temporelle, prepare/onnx_cache.h).
struct ShapeTwin {
  std::string name;
  std::int64_t channels = 0;  // 0 : libres dans le graphe, ceux de l'entrée nommée
  bool operator==(const ShapeTwin&) const = default;
};

struct ModelSource {
  std::vector<std::byte> graph;
  OnnxSummary summary;
  OnnxInput input;  // l'entrée nommée du graphe ; la première s'il les a toutes statiques ou jumelles
  // Les autres entrées libres de même forme qu'input, au nombre de canaux près (les sept images de la
  // stabilisation temporelle, prepare/onnx_frames.h, et leurs traits gardés, prepare/onnx_cache.h) : le
  // profil de construction leur donne les formes d'input, chacune avec ses canaux.
  std::vector<ShapeTwin> twins;
  std::string content_key;  // onnx_source_key : graphe et poids externes
};

// Le fichier ONNX entier, d'un seul read (de 1 octet à kMaxOnnxBytes) : ModelUnreadable sinon.
std::expected<std::vector<std::byte>, Refusal> read_onnx_bytes(const std::filesystem::path& file);

// Lit l'ONNX, vérifie son SHA-256, ses poids externes, son entrée et la précision de toutes.
// L'entrée est celle du nom donné ; un graphe aux entrées toutes statiques, ou toutes de même forme, peut
// les nommer autrement (sa première sert alors aux formes).
std::expected<ModelSource, Refusal> read_model(const gpu::ModelSpec& model, std::string_view input_name);

// Le type d'entrée du graphe doit être celui que ModelSpec annonce (la précision du backend en dépend).
std::expected<void, Refusal> check_precision(const gpu::ModelSpec& model, const OnnxInput& input);

}  // namespace kirari::prepare
