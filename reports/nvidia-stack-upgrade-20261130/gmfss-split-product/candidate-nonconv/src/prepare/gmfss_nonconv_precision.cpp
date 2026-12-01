// Dérivation autonome de nonconv-f32 sans ONNX/Python au runtime.
// Seule la source IFNet statique authentifiée est acceptée ; les poids des tours restent octet-pour-octet.
#include "prepare/gmfss_nonconv_precision.h"

#include <array>
#include <bit>
#include <cmath>
#include <expected>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "prepare/onnx_build.h"
#include "prepare/sha256.h"

namespace kirari::prepare {
namespace {
using kirari::prepare::onnx_build::as_text;
using kirari::prepare::onnx_build::int_attribute;
using kirari::prepare::onnx_build::Message;
using kirari::prepare::onnx_build::node;
using kirari::prepare::protobuf::Bytes;
using kirari::prepare::protobuf::Fields;
using kirari::prepare::protobuf::RawField;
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
  return name.starts_with("conv0/") || name.starts_with("convblock/") ||
         name.starts_with("lastconv/lastconv.0/");
}

Node read_node(Bytes raw) {
  Node n{.raw = raw, .name = named(raw, 3), .op = named(raw, 4), .in = {}, .out = {}};
  n.tower = tower_name(n.name);
  Fields fields(raw);
  RawField f;
  while (fields.next(f)) {
    if (f.number == 1 && f.delimited) n.in.push_back(as_text(f.payload));
    if (f.number == 2 && f.delimited) n.out.push_back(as_text(f.payload));
  }
  require(fields.ok() && !n.name.empty() && !n.op.empty(), "nœud incohérent");
  if (n.tower)
    require(
        n.op == "Conv" || n.op == "ConvTranspose" || n.op == "Mul" || n.op == "Add" || n.op == "LeakyRelu",
        "opérateur inattendu dans une tour");
  return n;
}

std::vector<std::byte> f16_to_f32(Bytes raw) {
  require(raw.size() % 2 == 0, "constante float16 tronquée");
  std::vector<std::byte> out;
  out.reserve(raw.size() * 2);
  for (std::size_t i = 0; i < raw.size(); i += 2) {
    const auto bits =
        std::to_integer<std::uint32_t>(raw[i]) | (std::to_integer<std::uint32_t>(raw[i + 1]) << 8U);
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
  while (scan.next(f))
    if (f.number == 2) half = f.scalar == 10;
  require(scan.ok(), "TensorProto tronqué");
  Message out;
  if (!half) return out.raw(data);
  ++count;
  Fields fields(data);
  bool bytes = false;
  while (fields.next(f)) {
    if (f.number == 2)
      out.varint(2, 1);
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
    if (change_to && f.number == 3 && f.scalar == 10)
      out.varint(3, 1);
    else if (f.number == 5 && f.delimited)
      out.message(5, promoted_tensor(f.payload, tensors));
    else
      out.raw(f.raw);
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

Message rename_tensor(Bytes raw, std::string_view name) {
  Fields fields(raw);
  RawField f;
  Message out;
  bool renamed = false;
  while (fields.next(f)) {
    if (f.number == 8) {
      require(!renamed && f.delimited, "nom de poids invalide");
      out.text(8, name);
      renamed = true;
    } else
      out.raw(f.raw);
  }
  require(fields.ok() && renamed, "nom de poids absent");
  return out;
}

Message precision_graph(Bytes raw) {
  std::vector<Node> nodes;
  std::map<std::string_view, Bytes> weights;
  std::set<std::string_view> nonconv_weights;
  Fields scan(raw);
  RawField f;
  while (scan.next(f)) {
    if (f.number == 1 && f.delimited)
      nodes.push_back(read_node(f.payload));
    else if (f.number == 5 && f.delimited) {
      auto name = named(f.payload, 8);
      require(!name.empty() && weights.emplace(name, f.payload).second, "poids dupliqué");
    } else
      require(f.number != 13, "value_info nouveau : transformation à revoir");
  }
  require(scan.ok() && nodes.size() == 785 && weights.size() == 120, "contrat IFNet différent");
  for (const auto& n : nodes) {
    if (n.op == "Conv" || n.op == "ConvTranspose") continue;
    for (auto input : n.in)
      if (weights.contains(input)) nonconv_weights.insert(input);
  }
  require(nonconv_weights.size() == 32, "poids résiduels inattendus");
  std::vector<Message> rewritten, clones;
  for (auto name : kInputs) {
    const auto tag = wrap(name);
    rewritten.push_back(cast(tag, name, tag, 1));
  }
  std::size_t conv = 0, constants = 0;
  for (const auto& n : nodes) {
    const bool is_conv = n.op == "Conv" || n.op == "ConvTranspose";
    const std::string prefix = "__kirari_conv16_" + std::to_string(conv);
    const std::string cast_in = prefix + "_in", cast_out = prefix + "_out";
    if (is_conv) {
      require(n.in.size() == 3 && n.out.size() == 1, "convolution inattendue");
      rewritten.push_back(cast(cast_in, wrap(n.in[0]), cast_in, 10));
    }
    Message out;
    Fields fields(n.raw);
    std::size_t input = 0;
    while (fields.next(f)) {
      if (f.number == 1 && f.delimited) {
        const auto name = as_text(f.payload);
        if (is_conv) {
          if (input == 0)
            out.text(1, cast_in);
          else {
            const auto clone = prefix + "_weight" + std::to_string(input);
            clones.push_back(rename_tensor(weights.at(name), clone));
            out.text(1, clone);
          }
        } else
          out.text(1, wrap(name));
        ++input;
      } else if (f.number == 2 && f.delimited)
        out.text(2, is_conv ? cast_out : wrap(as_text(f.payload)));
      else if (f.number == 5 && f.delimited)
        out.message(5, promoted_attr(f.payload, n.op == "Cast", constants));
      else
        out.raw(f.raw);
    }
    require(fields.ok(), "nœud tronqué");
    rewritten.push_back(std::move(out));
    if (is_conv) {
      rewritten.push_back(cast(cast_out, cast_out, wrap(n.out[0]), 1));
      ++conv;
    }
  }
  rewritten.push_back(cast(wrap(kMid), wrap(kMid), kMid, 10));
  require(constants == 10 && conv == 44U && rewritten.size() == 877U && clones.size() == 2 * conv,
          "nombre de transformations inattendu");
  Message out;
  Fields fields(raw);
  bool emitted_nodes = false, emitted_weights = false;
  std::size_t promoted = 0;
  while (fields.next(f)) {
    if (f.number == 1) {
      if (!emitted_nodes)
        for (const auto& n : rewritten) out.message(1, n);
      emitted_nodes = true;
    } else if (f.number == 5 && f.delimited) {
      if (!emitted_weights) {
        // Conserver l'ordre exact des initializers source, puis les clones convolution dans l'ordre des
        // nœuds.
        Fields ordered(raw);
        RawField item;
        while (ordered.next(item))
          if (item.number == 5 && item.delimited) {
            if (nonconv_weights.contains(named(item.payload, 8)))
              out.message(5, promoted_tensor(item.payload, promoted));
          }
        require(ordered.ok(), "poids tronqués");
        for (const auto& clone : clones) out.message(5, clone);
        emitted_weights = true;
      }
    } else
      out.raw(f.raw);
  }
  require(fields.ok() && emitted_nodes && emitted_weights && promoted == 32U, "graphe/poids tronqués");
  return out;
}
}  // namespace

std::expected<std::vector<std::byte>, Refusal> gmfss_nonconv_precision(std::span<const std::byte> bytes) {
  try {
    require(
        bytes.size() == 10736271 &&
            sha256_hex(as_text(bytes)) == "10889bcf408bb272864eb331d93702fe443b36020b192798be219d33f7c59d2a",
        "source IFNet non authentifiée");
    Message out;
    Fields fields(bytes);
    RawField f;
    bool done = false;
    while (fields.next(f)) {
      if (f.number == 7 && f.delimited) {
        require(!done, "deux graphes source");
        out.message(7, precision_graph(f.payload));
        done = true;
      } else
        out.raw(f.raw);
    }
    require(fields.ok() && done, "ModelProto invalide");
    require(out.data().size() == 10749750 &&
                sha256_hex(as_text(out.data())) ==
                    "dbdaef15d3b1809d35bd0c153b929acdbb0dd2b7551d030406afdfda1e3c0fde",
            "dérivation IFNet nonconv-f32 différente");
    return out.data();
  } catch (const std::exception& error) {
    return refuse(RefusalCode::GraphInvalid, error.what());
  }
}
}  // namespace kirari::prepare
