// Diagnostic CPU, dérivations exactes nonconv-f32 et full-f32.
// Réutilise les primitives protobuf déjà validées pour le flow-f32.
#define main original_flow_transform_main
#include "flow_transform_cpp.cpp"
#undef main

namespace {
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
    } else out.raw(f.raw);
  }
  require(fields.ok() && renamed, "nom de poids absent");
  return out;
}

Message precision_graph(Bytes raw, bool full) {
  std::vector<Node> nodes;
  std::map<std::string_view, Bytes> weights;
  std::set<std::string_view> nonconv_weights;
  Fields scan(raw);
  RawField f;
  while (scan.next(f)) {
    if (f.number == 1 && f.delimited) nodes.push_back(read_node(f.payload));
    else if (f.number == 5 && f.delimited) {
      auto name = named(f.payload, 8);
      require(!name.empty() && weights.emplace(name, f.payload).second, "poids dupliqué");
    } else require(f.number != 13, "value_info nouveau : transformation à revoir");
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
    const bool is_conv = !full && (n.op == "Conv" || n.op == "ConvTranspose");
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
          if (input == 0) out.text(1, cast_in);
          else {
            const auto clone = prefix + "_weight" + std::to_string(input);
            clones.push_back(rename_tensor(weights.at(name), clone));
            out.text(1, clone);
          }
        } else out.text(1, wrap(name));
        ++input;
      } else if (f.number == 2 && f.delimited)
        out.text(2, is_conv ? cast_out : wrap(as_text(f.payload)));
      else if (f.number == 5 && f.delimited)
        out.message(5, promoted_attr(f.payload, n.op == "Cast", constants));
      else out.raw(f.raw);
    }
    require(fields.ok(), "nœud tronqué");
    rewritten.push_back(std::move(out));
    if (is_conv) {
      rewritten.push_back(cast(cast_out, cast_out, wrap(n.out[0]), 1));
      ++conv;
    }
  }
  rewritten.push_back(cast(wrap(kMid), wrap(kMid), kMid, 10));
  require(constants == 10 && conv == (full ? 0U : 44U) &&
              rewritten.size() == (full ? 789U : 877U) && clones.size() == 2 * conv,
          "nombre de transformations inattendu");
  Message out;
  Fields fields(raw);
  bool emitted_nodes = false, emitted_weights = false;
  std::size_t promoted = 0;
  while (fields.next(f)) {
    if (f.number == 1) {
      if (!emitted_nodes) for (const auto& n : rewritten) out.message(1, n);
      emitted_nodes = true;
    } else if (f.number == 5 && f.delimited) {
      if (!emitted_weights) {
        // Conserver l'ordre exact des initializers source, puis les clones convolution dans l'ordre des nœuds.
        Fields ordered(raw);
        RawField item;
        while (ordered.next(item)) if (item.number == 5 && item.delimited) {
          if (full || nonconv_weights.contains(named(item.payload, 8)))
            out.message(5, promoted_tensor(item.payload, promoted));
        }
        require(ordered.ok(), "poids tronqués");
        for (const auto& clone : clones) out.message(5, clone);
        emitted_weights = true;
      }
    } else out.raw(f.raw);
  }
  require(fields.ok() && emitted_nodes && emitted_weights && promoted == (full ? 120U : 32U),
          "graphe/poids tronqués");
  return out;
}
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 4 && (std::string_view(argv[1]) == "nonconv-f32" || std::string_view(argv[1]) == "full-f32"),
          "nonconv_transform_cpp nonconv-f32|full-f32 SOURCE.onnx DEST.onnx");
  const bool full = std::string_view(argv[1]) == "full-f32";
  const std::filesystem::path source = argv[2], dest = argv[3];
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
      out.message(7, precision_graph(f.payload, full));
      done = true;
    } else out.raw(f.raw);
  }
  require(fields.ok() && done, "ModelProto invalide");
  const auto sha = kirari::prepare::sha256_hex(as_text(out.data()));
  const auto expected = full ? "796bcaf98e0d3fa5b0cff301c45420a1449aeab470f10439867b617d3fd57863"
                             : "dbdaef15d3b1809d35bd0c153b929acdbb0dd2b7551d030406afdfda1e3c0fde";
  require(sha == expected, "identité IFNet précise différente : " + sha);
  std::ofstream file(dest, std::ios::binary | std::ios::noreplace);
  require(bool(file.write(reinterpret_cast<const char*>(out.data().data()), static_cast<std::streamsize>(out.data().size()))), "écriture");
  std::cout << argv[1] << " C++ : " << out.data().size() << " octets SHA " << sha << '\n';
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
