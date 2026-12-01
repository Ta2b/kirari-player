// Prototype CPU autonome : reproduire le dérivé flow-f32 sans ONNX/Python au runtime.
// Seule la source IFNet statique authentifiée est acceptée ; les poids des tours restent octet-pour-octet.
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "prepare/onnx_build.h"
#include "prepare/sha256.h"

namespace {
using kirari::prepare::onnx_build::as_text;
using kirari::prepare::onnx_build::int_attribute;
using kirari::prepare::onnx_build::Message;
using kirari::prepare::onnx_build::node;
using kirari::prepare::protobuf::Bytes;
using kirari::prepare::protobuf::Fields;
using kirari::prepare::protobuf::RawField;
constexpr std::string_view kSource = "10889bcf408bb272864eb331d93702fe443b36020b192798be219d33f7c59d2a";
constexpr std::string_view kMid = "/ifnet/Add_16_output_0";
constexpr std::array<std::string_view, 3> kInputs{"half0", "half1", "time"};

void require(bool ok, std::string_view error) {
  if (!ok) throw std::runtime_error(std::string(error));
}

std::string_view named(Bytes data, std::uint32_t field_name) {
  Fields fields(data);
  RawField f;
  while (fields.next(f))
    if (f.number == field_name && f.delimited) return as_text(f.payload);
  require(fields.ok(), "protobuf tronqué");
  return {};
}

struct Node {
  Bytes raw;
  std::string_view name, op;
  std::vector<std::string_view> in, out;
  bool tower = false;
};

bool tower_name(std::string_view name) {
  constexpr std::string_view prefix = "/ifnet/block";
  if (!name.starts_with(prefix)) return false;
  name.remove_prefix(prefix.size());
  if (name.size() < 2 || name[0] < '0' || name[0] > '3' || name[1] != '/') return false;
  name.remove_prefix(2);
  return name.starts_with("conv0/") || name.starts_with("convblock/") || name.starts_with("lastconv/lastconv.0/");
}

Node read_node(Bytes raw) {
  Node n{.raw = raw, .name = named(raw, 3), .op = named(raw, 4)};
  n.tower = tower_name(n.name);
  Fields fields(raw);
  RawField f;
  while (fields.next(f)) {
    if (f.number == 1 && f.delimited) n.in.push_back(as_text(f.payload));
    if (f.number == 2 && f.delimited) n.out.push_back(as_text(f.payload));
  }
  require(fields.ok() && !n.name.empty() && !n.op.empty(), "nœud incohérent");
  if (n.tower)
    require(n.op == "Conv" || n.op == "ConvTranspose" || n.op == "Mul" || n.op == "Add" || n.op == "LeakyRelu",
            "opérateur inattendu dans une tour");
  return n;
}

std::vector<std::byte> f16_to_f32(Bytes raw) {
  require(raw.size() % 2 == 0, "constante float16 tronquée");
  std::vector<std::byte> out;
  out.reserve(raw.size() * 2);
  for (std::size_t i = 0; i < raw.size(); i += 2) {
    const auto bits = std::to_integer<std::uint32_t>(raw[i]) | (std::to_integer<std::uint32_t>(raw[i + 1]) << 8U);
    const int exponent = static_cast<int>((bits >> 10U) & 31U);
    const int mantissa = static_cast<int>(bits & 1023U);
    require(exponent != 31, "constante non finie");
    float value = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -24)
                                : std::ldexp(1.F + static_cast<float>(mantissa) / 1024.F, exponent - 15);
    if (bits & 0x8000U) value = -value;
    const auto f = std::bit_cast<std::uint32_t>(value);
    for (unsigned b = 0; b < 4; ++b) out.push_back(static_cast<std::byte>((f >> (8U * b)) & 255U));
  }
  return out;
}

Message promoted_tensor(Bytes data, std::size_t& count) {
  bool half = false;
  Fields scan(data);
  RawField f;
  while (scan.next(f)) if (f.number == 2) half = f.scalar == 10;
  require(scan.ok(), "TensorProto tronqué");
  Message out;
  if (!half) return out.raw(data);
  ++count;
  Fields fields(data);
  bool bytes = false;
  while (fields.next(f)) {
    if (f.number == 2) out.varint(2, 1);
    else if (f.number == 9 && f.delimited) {
      const auto converted = f16_to_f32(f.payload);
      out.bytes(9, converted);
      bytes = true;
    } else {
      require(f.number == 1 || f.number == 8, "constante FP16 au format non supporté");
      out.raw(f.raw);
    }
  }
  require(fields.ok() && bytes, "constante FP16 sans raw_data");
  return out;
}

Message promoted_attr(Bytes data, bool cast, std::size_t& tensors) {
  const bool change_to = cast && named(data, 1) == "to";
  Fields fields(data);
  RawField f;
  Message out;
  while (fields.next(f)) {
    if (change_to && f.number == 3 && f.scalar == 10) out.varint(3, 1);
    else if (f.number == 5 && f.delimited) out.message(5, promoted_tensor(f.payload, tensors));
    else out.raw(f.raw);
  }
  require(fields.ok(), "attribut tronqué");
  return out;
}

Message cast(std::string_view name, std::string_view source, std::string_view result, int type) {
  auto out = node("Cast", name, std::array{source}, result);
  out.message(5, int_attribute("to", type));
  return out;
}

std::string wrap(std::string_view name) {
  for (std::size_t i = 0; i < kInputs.size(); ++i)
    if (name == kInputs[i]) return "__kirari_in32_" + std::to_string(i);
  if (name == kMid) return "__kirari_out32_0";
  return std::string(name);
}

Message graph(Bytes raw) {
  std::vector<Node> nodes;
  std::set<std::string_view> weights, tower_outputs, outer_inputs;
  Fields scan(raw);
  RawField f;
  std::size_t tower_count = 0;
  while (scan.next(f)) {
    if (f.number == 1 && f.delimited) {
      auto& n = nodes.emplace_back(read_node(f.payload));
      if (n.tower) {
        ++tower_count;
        tower_outputs.insert(n.out.begin(), n.out.end());
      } else outer_inputs.insert(n.in.begin(), n.in.end());
    } else if (f.number == 5 && f.delimited) {
      const auto name = named(f.payload, 8);
      require(!name.empty(), "poids sans nom");
      weights.insert(name);
    } else require(f.number != 13, "value_info nouveau : transformation à revoir");
  }
  require(scan.ok() && nodes.size() == 785 && tower_count == 148 && weights.size() == 120,
          "contrat IFNet différent");
  for (auto weight : weights) require(!outer_inputs.contains(weight), "poids partagé hors tours");
  std::map<std::string_view, std::string> entries, exits;
  for (auto name : tower_outputs)
    if (outer_inputs.contains(name)) exits.emplace(name, "__kirari_tower16_out_" + std::to_string(exits.size()));
  require(exits.size() == 4, "frontières sortie tours différentes");
  std::vector<Message> rewritten;
  for (auto name : kInputs) {
    const auto tag = wrap(name);
    rewritten.push_back(cast(tag, name, tag, 1));
  }
  std::size_t tensors = 0;
  for (const Node& n : nodes) {
    Message out;
    Fields fields(n.raw);
    std::vector<std::string_view> changed;
    while (fields.next(f)) {
      if ((f.number == 1 || f.number == 2) && f.delimited) {
        const std::string_view original = as_text(f.payload);
        std::string name = wrap(original);
        if (n.tower) {
          if (auto exit = exits.find(original); exit != exits.end()) {
            name = exit->second;
            if (f.number == 2) changed.push_back(original);
          } else if (f.number == 1 && !tower_outputs.contains(original) && !weights.contains(original)) {
            auto [entry, added] = entries.emplace(original, "__kirari_tower16_in_" + std::to_string(entries.size()));
            if (added) rewritten.push_back(cast(entry->second, name, entry->second, 10));
            name = entry->second;
          }
        }
        out.text(f.number, name);
      } else if (f.number == 5 && f.delimited && !n.tower) {
        out.message(5, promoted_attr(f.payload, n.op == "Cast", tensors));
      } else out.raw(f.raw);
    }
    require(fields.ok(), "nœud tronqué");
    rewritten.push_back(std::move(out));
    for (auto name : changed) rewritten.push_back(cast(exits.at(name), exits.at(name), name, 1));
  }
  rewritten.push_back(cast(wrap(kMid), wrap(kMid), kMid, 10));
  require(entries.size() == 4 && tensors == 10 && rewritten.size() == 797,
          "nombre de transformations inattendu");
  Message out;
  Fields fields(raw);
  bool emitted = false;
  while (fields.next(f)) {
    if (f.number == 1) {
      if (!emitted) for (const auto& n : rewritten) out.message(1, n);
      emitted = true;
    } else out.raw(f.raw);
  }
  require(fields.ok() && emitted, "graphe tronqué");
  return out;
}
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 3, "flow_transform_cpp SOURCE.onnx DEST.onnx");
  const std::filesystem::path source = argv[1], dest = argv[2];
  require(std::filesystem::file_size(source) == 10736271 && !std::filesystem::exists(dest), "source/sortie");
  std::vector<std::byte> bytes(std::filesystem::file_size(source));
  std::ifstream input(source, std::ios::binary);
  require(bool(input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))), "lecture");
  require(kirari::prepare::sha256_hex(as_text(bytes)) == kSource, "source non authentifiée");
  Message out;
  Fields fields(bytes);
  RawField f;
  bool done = false;
  while (fields.next(f)) {
    if (f.number == 7 && f.delimited) {
      require(!done, "deux graphes source");
      out.message(7, graph(f.payload));
      done = true;
    } else out.raw(f.raw);
  }
  require(fields.ok() && done, "ModelProto invalide");
  std::ofstream file(dest, std::ios::binary | std::ios::noreplace);
  require(bool(file.write(reinterpret_cast<const char*>(out.data().data()), static_cast<std::streamsize>(out.data().size()))), "écriture");
  std::cout << "flow-f32 C++ : " << out.data().size() << " octets SHA " << kirari::prepare::sha256_hex(as_text(out.data())) << '\n';
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
