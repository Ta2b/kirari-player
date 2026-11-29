// Lecture minimale d'un ONNX au niveau du format protobuf, sans dépendance onnx.
//
// Repris de animejanai-inference-rtx@118c272 src/onnx_flow.cpp:14-58 (lecteur
// protobuf) et 104-176 (aji_onnx_external_locations). Le résumé du graphe
// (entrées, nombre de GridSample) est propre à kirari : il sert à choisir les
// réglages de construction et à refuser une précision qui ne correspond pas.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "core/types.h"

namespace kirari::prepare {

// TensorProto.DataType d'ONNX, pour les types qui nous concernent.
enum class OnnxType : std::int32_t {
  Undefined = 0,
  Float = 1,
  Uint8 = 2,
  Int8 = 3,
  Float16 = 10,
};

struct OnnxInput {
  std::string name;
  std::int32_t elem_type = 0;      // OnnxType, ou un autre code ONNX
  std::vector<std::int64_t> dims;  // -1 : dimension symbolique ou absente
  bool is_static() const;
};

struct OnnxSummary {
  std::vector<OnnxInput> inputs;                // entrées du graphe, initialiseurs exclus
  std::vector<std::string> external_locations;  // triés, sans doublon
  std::size_t grid_samples = 0;                 // nœuds GridSample du graphe principal
  std::size_t nodes = 0;                        // nœuds du graphe principal
};

// Emplacements de tous les poids externes (graphes imbriqués, tenseurs creux et
// fonctions compris), dédoublonnés. Des métadonnées malformées sont refusées.
std::expected<std::vector<std::string>, Refusal> onnx_external_locations(std::span<const std::byte> model);

std::expected<OnnxSummary, Refusal> scan_onnx(std::span<const std::byte> model);

// Sorties du graphe principal, dans l'ordre des ValueInfoProto et avec les dimensions déclarées.
std::expected<std::vector<OnnxInput>, Refusal> onnx_declared_outputs(std::span<const std::byte> model);

// L'empreinte (SHA-256 du type, des dimensions et des octets) de chaque initialiseur de ce nom du graphe
// principal. Un nom absent n'y figure pas. Sert à savoir si deux noms portent les mêmes poids (C04-05).
std::expected<std::map<std::string, std::string, std::less<>>, Refusal> initializer_digests(
    std::span<const std::byte> model, const std::set<std::string, std::less<>>& names);

// Un emplacement de poids reste sous le dossier du modèle : relatif, sans « .. »,
// sans « \ » ni « : » (repris de model_identity.cpp:52-60).
bool is_safe_location(const std::string& location);
// Un nom de morceau lu dans un manifeste : un nom de fichier seul qu'aucun système ne lit autrement (ni
// dossier, ni « : » d'un lecteur ou d'un flux NTFS, ni nom réservé de Windows) (C04-08).
bool is_piece_file_name(std::string_view name);

}  // namespace kirari::prepare
