// Repris de animejanai-inference-rtx@118c272 src/onnx_flow.cpp:14-58 et 104-176,
// et src/model_identity.cpp:52-60 pour is_safe_location (sans le refus de
// « model.onnx », propre à l'instantané du fork que kirari ne fait pas). Les numéros de champ
// sont ceux d'onnx.proto (ONNX 1.19.1) ; on ne descend que dans les messages
// déclarés : les octets bruts d'un tenseur ne sont jamais lus comme du protobuf.
#include "prepare/onnx_scan.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <optional>
#include <set>
#include <string_view>
#include <utility>

#include "core/text.h"
#include "prepare/protobuf_fields.h"
#include "prepare/sha256.h"
#include "prepare/utf8.h"

namespace kirari::prepare {
namespace {

using Bytes = std::span<const std::byte>;

std::unexpected<Refusal> malformed(std::string detail) {
  return std::unexpected(Refusal{RefusalCode::ModelUnreadable, std::move(detail)});
}

// Le lecteur du format filaire est celui de gpu/ir (protobuf_fields.h, P1.31) : un second décodeur,
// ici, tronquait le numéro de champ en 32 bits et acceptait un dixième octet de varint quelconque, et
// deux lectures du même fichier ne s'accordaient pas (A04-10).
using Field = protobuf::RawField;
using Reader = protobuf::Fields;

std::string as_text(Bytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

enum class Kind : std::uint8_t { Model, Graph, Node, Attribute, Tensor, Sparse, Function, Training };

// Le type du message contenu dans le champ number d'un message kind, s'il en contient un.
std::optional<Kind> child_kind(Kind kind, std::uint32_t number) {
  switch (kind) {
    case Kind::Model:
      if (number == 7) return Kind::Graph;
      if (number == 20) return Kind::Training;
      if (number == 25) return Kind::Function;
      return std::nullopt;
    case Kind::Graph:
      if (number == 1) return Kind::Node;
      if (number == 5) return Kind::Tensor;
      if (number == 15) return Kind::Sparse;
      return std::nullopt;
    case Kind::Node:
      return number == 5 ? std::optional(Kind::Attribute) : std::nullopt;
    case Kind::Attribute:
      if (number == 5 || number == 10) return Kind::Tensor;
      if (number == 6 || number == 11) return Kind::Graph;
      if (number == 22 || number == 23) return Kind::Sparse;
      return std::nullopt;
    case Kind::Sparse:
      return number == 1 || number == 2 ? std::optional(Kind::Tensor) : std::nullopt;
    case Kind::Function:
      if (number == 7) return Kind::Node;
      if (number == 11) return Kind::Attribute;
      return std::nullopt;
    case Kind::Training:
      return number == 1 || number == 2 ? std::optional(Kind::Graph) : std::nullopt;
    case Kind::Tensor:
      return std::nullopt;
  }
  return std::nullopt;
}

class LocationWalker {
 public:
  std::expected<void, Refusal> walk(Bytes data, Kind kind, unsigned depth) {
    if (depth > 64) return malformed("métadonnées ONNX imbriquées au-delà de 64 niveaux");
    Reader reader(data);
    Field field;
    bool external = false;
    bool metadata = false;
    bool graph = false;
    std::string location;
    while (reader.next(field)) {
      if (kind == Kind::Tensor && field.number == 14) external = field.scalar == 1;  // data_location
      if (!field.delimited) continue;
      if (kind == Kind::Tensor && field.number == 13) {  // external_data
        metadata = true;
        auto entry = read_entry(field.payload);
        if (!entry) return std::unexpected(entry.error());
        if (entry->first == "location") {
          if (!location.empty() && location != entry->second)
            return malformed("emplacements de poids contradictoires");
          location = entry->second;
        }
        continue;
      }
      const auto child = child_kind(kind, field.number);
      if (!child) continue;
      if (kind == Kind::Model && *child == Kind::Graph) graph = true;
      if (auto ok = walk(field.payload, *child, depth + 1); !ok) return ok;
    }
    if (!reader.ok()) return malformed("métadonnées de poids ONNX malformées");
    if (kind == Kind::Model && !graph) return malformed("graphe ONNX absent");
    if (kind == Kind::Tensor && (external || metadata)) {
      // Un emplacement qui n'est pas de l'UTF-8 ferait lever path_from_utf8 sous Windows (A04-01).
      if (location.empty() || location.find('\0') != std::string::npos || !is_utf8(location)) {
        return malformed("emplacement de poids absent ou invalide");
      }
      found_.insert(location);
    }
    return {};
  }

  std::vector<std::string> locations() const { return {found_.begin(), found_.end()}; }

 private:
  // StringStringEntryProto : key = 1, value = 2.
  static std::expected<std::pair<std::string, std::string>, Refusal> read_entry(Bytes data) {
    Reader reader(data);
    Field field;
    std::pair<std::string, std::string> entry;
    while (reader.next(field)) {
      if (field.delimited && field.number == 1) entry.first = as_text(field.payload);
      if (field.delimited && field.number == 2) entry.second = as_text(field.payload);
    }
    if (!reader.ok()) return malformed("external_data ONNX malformé");
    return entry;
  }

  std::set<std::string> found_;
};

// TensorShapeProto.Dimension : dim_value = 1, dim_param = 2.
std::int64_t read_dimension(Bytes data) {
  Reader reader(data);
  Field field;
  std::int64_t value = -1;
  while (reader.next(field)) {
    if (!field.delimited && field.number == 1) value = static_cast<std::int64_t>(field.scalar);
  }
  return reader.ok() && value > 0 ? value : -1;
}

// ValueInfoProto : name = 1, type = 2 ; TypeProto.tensor_type = 1 ;
// TypeProto.Tensor : elem_type = 1, shape = 2 ; TensorShapeProto.dim = 1.
bool read_input(Bytes data, OnnxInput& input) {
  Reader info(data);
  Field field;
  while (info.next(field)) {
    if (field.delimited && field.number == 1) input.name = as_text(field.payload);
    if (!field.delimited || field.number != 2) continue;
    Reader type(field.payload);
    Field tensor;
    while (type.next(tensor)) {
      if (!tensor.delimited || tensor.number != 1) continue;
      Reader parts(tensor.payload);
      Field part;
      while (parts.next(part)) {
        if (!part.delimited && part.number == 1) input.elem_type = static_cast<std::int32_t>(part.scalar);
        if (!part.delimited || part.number != 2) continue;
        Reader shape(part.payload);
        Field dim;
        while (shape.next(dim)) {
          if (dim.delimited && dim.number == 1) input.dims.push_back(read_dimension(dim.payload));
        }
        if (!shape.ok()) return false;
      }
      if (!parts.ok()) return false;
    }
    if (!type.ok()) return false;
  }
  return info.ok();
}

// GraphProto : node = 1 (NodeProto.op_type = 4), initializer = 5 (TensorProto.name = 8), input = 11.
std::expected<void, Refusal> read_graph(Bytes data, OnnxSummary& summary) {
  Reader graph(data);
  Field field;
  std::set<std::string> initializers;
  std::vector<OnnxInput> inputs;
  while (graph.next(field)) {
    if (!field.delimited) continue;
    if (field.number == 1 || field.number == 5) {
      Reader inner(field.payload);
      Field item;
      const std::uint32_t wanted = field.number == 1 ? 4 : 8;
      while (inner.next(item)) {
        if (!item.delimited || item.number != wanted) continue;
        if (field.number == 1 && as_text(item.payload) == "GridSample") ++summary.grid_samples;
        if (field.number == 5) initializers.insert(as_text(item.payload));
      }
      if (!inner.ok()) return malformed("nœud ou initialiseur ONNX malformé");
      if (field.number == 1) ++summary.nodes;
    } else if (field.number == 11) {
      OnnxInput input;
      if (!read_input(field.payload, input)) return malformed("entrée ONNX malformée");
      inputs.push_back(std::move(input));
    }
  }
  if (!graph.ok()) return malformed("graphe ONNX malformé");
  for (OnnxInput& input : inputs) {
    if (!initializers.contains(input.name)) summary.inputs.push_back(std::move(input));
  }
  return {};
}

}  // namespace

bool OnnxInput::is_static() const {
  return !dims.empty() && std::ranges::all_of(dims, [](std::int64_t d) { return d > 0; });
}

std::expected<std::vector<std::string>, Refusal> onnx_external_locations(Bytes model) {
  if (model.empty()) return malformed("ONNX vide");
  LocationWalker walker;
  if (auto ok = walker.walk(model, Kind::Model, 0); !ok) return std::unexpected(ok.error());
  return walker.locations();
}

std::expected<OnnxSummary, Refusal> scan_onnx(Bytes model) {
  auto locations = onnx_external_locations(model);
  if (!locations) return std::unexpected(locations.error());
  OnnxSummary summary{.external_locations = std::move(*locations)};
  Reader top(model);
  Field field;
  while (top.next(field)) {
    if (!field.delimited || field.number != 7) continue;
    if (auto ok = read_graph(field.payload, summary); !ok) return std::unexpected(ok.error());
  }
  if (!top.ok()) return malformed("ONNX malformé");
  return summary;
}

std::expected<std::vector<OnnxInput>, Refusal> onnx_declared_outputs(Bytes model) {
  std::vector<OnnxInput> outputs;
  Reader top(model);
  Field field;
  while (top.next(field)) {
    if (!field.delimited || field.number != 7) continue;
    Reader graph(field.payload);
    Field item;
    while (graph.next(item)) {
      if (!item.delimited || item.number != 12) continue;  // GraphProto.output
      OnnxInput output;
      if (!read_input(item.payload, output)) return malformed("sortie ONNX malformée");
      outputs.push_back(std::move(output));
    }
    if (!graph.ok()) return malformed("graphe ONNX malformé");
  }
  if (!top.ok() || outputs.empty()) return malformed("ONNX sans sorties déclarées");
  return outputs;
}

std::expected<std::map<std::string, std::string, std::less<>>, Refusal> initializer_digests(
    Bytes model, const std::set<std::string, std::less<>>& names) {
  std::map<std::string, std::string, std::less<>> digests;
  Reader top(model);
  Field field;
  while (top.next(field)) {
    if (!field.delimited || field.number != 7) continue;
    Reader graph(field.payload);
    Field item;
    while (graph.next(item)) {
      if (!item.delimited || item.number != 5) continue;
      // TensorProto : tout sauf le nom (champ 8), mis bout à bout avec le numéro de chaque champ.
      std::string name;
      std::string content;
      Reader tensor(item.payload);
      Field part;
      while (tensor.next(part)) {
        if (part.delimited && part.number == 8) {
          name = as_text(part.payload);
          continue;
        }
        content += std::to_string(part.number) + (part.delimited ? ":" : "=");
        if (part.delimited) {
          content += std::to_string(part.payload.size()) + ":";
          content.append(reinterpret_cast<const char*>(part.payload.data()), part.payload.size());
        } else {
          content += std::to_string(part.scalar);
        }
        content += ';';
      }
      if (!tensor.ok()) return malformed("initialiseur ONNX malformé");
      if (names.contains(name)) digests.insert_or_assign(std::move(name), sha256_hex(content));
    }
    if (!graph.ok()) return malformed("graphe ONNX malformé");
  }
  if (!top.ok()) return malformed("ONNX malformé");
  return digests;
}

namespace {

// Un nom que Windows réserve à un périphérique (CON, NUL, COM1, COM¹, CONIN$…), avec ou sans extension,
// quelle que soit la casse. Les espaces qui suivent la base s'en vont (« CON .bin » ouvre CON).
bool reserved_device_name(std::string_view component) {
  const std::size_t dot = component.find('.');
  std::string base(component.substr(0, dot));
  while (!base.empty() && base.back() == ' ') base.pop_back();
  for (char& c : base) c = core::ascii_upper(c);
  if (base == "CON" || base == "PRN" || base == "AUX" || base == "NUL" || base == "CONIN$" ||
      base == "CONOUT$") {
    return true;
  }
  if (!base.starts_with("COM") && !base.starts_with("LPT")) return false;
  const std::string_view digit = std::string_view(base).substr(3);
  // Un chiffre de 1 à 9, ou l'exposant ¹ ² ³ (U+00B9, U+00B2, U+00B3), que Windows traite de même.
  if (digit.size() == 1) return digit[0] >= '1' && digit[0] <= '9';
  return digit == "\xC2\xB9" || digit == "\xC2\xB2" || digit == "\xC2\xB3";
}

// Un caractère que Windows refuse dans un nom de fichier.
bool windows_forbidden_char(char c) {
  return static_cast<unsigned char>(c) < 0x20 || std::string_view("<>:\"|?*").contains(c);
}

// Un composant que Windows lirait autrement qu'écrit (un point ou une espace finale s'en va), qui contient un
// caractère interdit ou que Windows réserve à un périphérique. Refusé sur tous les systèmes : le même modèle
// doit être refusé partout (B04-05, C04-03).
bool windows_hostile_component(std::string_view component) {
  if (component.empty() || component == "." || component == "..") return false;
  return component.back() == '.' || component.back() == ' ' ||
         std::ranges::any_of(component, windows_forbidden_char) || reserved_device_name(component);
}

}  // namespace

bool is_safe_location(const std::string& location) {
  if (!is_utf8(location)) return false;  // path_from_utf8 lèverait sous Windows (A04-01)
  const std::filesystem::path relative = path_from_utf8(location);
  // has_root_path : sous Windows, « /etc/passwd » n'est pas absolu (pas de lecteur) mais part de
  // la racine du lecteur courant ; « C:poids.bin » a un lecteur sans racine.
  if (location.empty() || relative.has_root_path() || location.find('\\') != std::string::npos ||
      location.find(':') != std::string::npos) {
    return false;
  }
  if (std::ranges::any_of(relative, [](const std::filesystem::path& part) { return part == ".."; }))
    return false;
  std::size_t start = 0;
  while (start <= location.size()) {
    const std::size_t end = std::min(location.find('/', start), location.size());
    if (windows_hostile_component(std::string_view(location).substr(start, end - start))) return false;
    start = end + 1;
  }
  return true;
}

bool is_piece_file_name(std::string_view name) {
  return !name.empty() && name.find('/') == std::string_view::npos && is_safe_location(std::string(name));
}

}  // namespace kirari::prepare
