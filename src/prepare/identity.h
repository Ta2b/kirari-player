// Identité d'un modèle : clés de contenu et de programme, au bit près celles du fork.
//
// Repris de animejanai-inference-rtx@118c272 :
//   src/program_identity.h:6-80   Program et program_key (clé « animejanai-program-key-v3 »)
//   src/content_identity.h:84-113 files (encadrement « animejanai-content-v1 »)
//   src/model_identity.cpp:20-27  clé de contenu ONNX (« onnx-source-v2 »)
// Les exceptions du fork deviennent des refus ; les clés ne changent pas.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::prepare {

// Seul TensorRt entre dans une clé publiée ; les deux valeurs restantes gardent leur rang.
enum class ProgramFormat : std::uint8_t { OnnxExport, TensorRt };
enum class IoPolicy : std::uint8_t { SourceDefined, Specialized };

struct Binding {
  std::string name;
  std::string type;
  std::vector<std::int64_t> dimensions;  // -1 : dimension symbolique
};

// Tout ce dont dépend un programme compilé : source, conversion, options, outil, appareil.
struct Program {
  ProgramFormat format = ProgramFormat::OnnxExport;
  std::string source_scheme;
  std::string source_digest;  // graphe ET chaque ressource externe
  std::string converter;
  std::uint64_t converter_version = 0;
  std::string options;            // options effectives exactes, précision comprise
  std::string build_environment;  // préfixe d'environnement du constructeur, s'il y en a un
  IoPolicy io_policy = IoPolicy::SourceDefined;
  std::vector<Binding> bindings;  // seulement en IoPolicy::Specialized
  std::string compiler;
  std::string runtime;
  std::string device;
};

std::expected<std::string, Refusal> program_key(Program program);

// Un fichier sous son nom logique : seuls ce nom, la taille et les octets comptent.
struct NamedFile {
  std::string name;
  std::filesystem::path path;
};

std::expected<std::string, Refusal> files_digest(std::string_view domain, std::vector<NamedFile> files);

inline constexpr std::string_view kOnnxSourceScheme = "onnx-source-v2";

// Clé de contenu d'un ONNX : son graphe et chacun de ses poids externes, rangés
// sous folder aux emplacements donnés (relatifs, déjà validés).
std::expected<std::string, Refusal> onnx_source_key(std::span<const std::byte> graph,
                                                    const std::filesystem::path& folder,
                                                    std::span<const std::string> locations);

}  // namespace kirari::prepare
