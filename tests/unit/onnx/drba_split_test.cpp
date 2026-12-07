// Découpe de DistilDRBA en quatre morceaux (onnx/drba_split.h) : la reconnaissance de la structure sur un
// graphe fabriqué depuis le câblage attendu (drba_expected_wiring), ses refus, le manifeste, la dérivation
// et, quand le modèle du lecteur est sur la machine, la découpe du vrai DistilDRBA v2 lite.
#include "onnx/drba_split.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "onnx/model_source.h"
#include "onnx/onnx_scan.h"
#include "onnx/onnx_split.h"
#include "onnx/sha256.h"
#include "support.h"

#ifndef KIRARI_DRBA_MODEL_DIR
#define KIRARI_DRBA_MODEL_DIR ""
#endif

namespace kirari::onnx {
namespace {

using Bytes = std::vector<std::byte>;

void varint(Bytes& out, std::uint64_t v) {
  while (v >= 0x80U) {
    out.push_back(static_cast<std::byte>((v & 0x7fU) | 0x80U));
    v >>= 7U;
  }
  out.push_back(static_cast<std::byte>(v));
}
void delimited(Bytes& out, std::uint32_t number, const Bytes& payload) {
  varint(out, (std::uint64_t{number} << 3U) | 2U);
  varint(out, payload.size());
  out.insert(out.end(), payload.begin(), payload.end());
}
void integer(Bytes& out, std::uint32_t number, std::uint64_t value) {
  varint(out, (std::uint64_t{number} << 3U) | 0U);
  varint(out, value);
}
Bytes text(std::string_view s) {
  return {reinterpret_cast<const std::byte*>(s.data()),
          reinterpret_cast<const std::byte*>(s.data()) + s.size()};
}

struct Attr {
  std::string name;
  std::string str;
  std::int64_t num = 0;
  bool is_text = false;
  Bytes tensor;  // TensorProto d'un attribut « value » (Constant)
};

Bytes attribute(const Attr& a) {
  Bytes out;
  delimited(out, 1, text(a.name));
  if (!a.tensor.empty()) {
    delimited(out, 5, a.tensor);
  } else if (a.is_text) {
    delimited(out, 4, text(a.str));
  } else {
    integer(out, 3, static_cast<std::uint64_t>(a.num));
  }
  return out;
}

Bytes node(std::string_view name, std::string_view op, const std::vector<std::string>& in,
           const std::vector<std::string>& out, const std::vector<Attr>& attrs = {}) {
  Bytes n;
  for (const std::string& i : in) delimited(n, 1, text(i));
  for (const std::string& o : out) delimited(n, 2, text(o));
  delimited(n, 3, text(name));
  delimited(n, 4, text(op));
  for (const Attr& a : attrs) delimited(n, 5, attribute(a));
  return n;
}

// TensorProto dims = {n}, type, raw_data.
Bytes tensor(std::string_view name, std::int32_t type, std::int64_t n, const Bytes& raw) {
  Bytes t;
  integer(t, 1, static_cast<std::uint64_t>(n));
  integer(t, 2, static_cast<std::uint64_t>(type));
  if (!name.empty()) delimited(t, 8, text(name));
  delimited(t, 9, raw);
  return t;
}
Bytes floats(const std::vector<double>& values) {
  Bytes raw(values.size() * 4);
  std::size_t i = 0;
  for (const double v : values) {
    const auto bits = std::bit_cast<std::uint32_t>(static_cast<float>(v));
    std::memcpy(raw.data() + 4 * i++, &bits, 4);
  }
  return raw;
}

Bytes value_info(std::string_view name, std::int32_t type, std::vector<std::int64_t> dims) {
  Bytes shape;
  for (const std::int64_t d : dims) {
    Bytes one;
    integer(one, 1, static_cast<std::uint64_t>(d));
    delimited(shape, 1, one);
  }
  Bytes inner;
  integer(inner, 1, static_cast<std::uint64_t>(type));
  delimited(inner, 2, shape);
  Bytes t;
  delimited(t, 1, inner);
  Bytes info;
  delimited(info, 1, text(name));
  delimited(info, 2, t);
  return info;
}

// Un DistilDRBA en miniature : tous les nœuds du câblage attendu, avec leurs entrées, leurs constantes et
// leurs attributs, sans poids. edit : change le câblage avant la fabrication (pour fabriquer un graphe qui
// s'écarte).
struct Edit {
  int tail = 4;
  std::int64_t align_corners = 1;
  bool extra_resize = false;
  // Donne un poids aux couches de l'encodeur ; celui de /encode/cnn3_2/ConvTranspose est « w_alt » (autres
  // octets) ou « w_twin » (mêmes octets sous un autre nom). Vide : pas de poids dans le graphe.
  std::string encoder_weights;
  bool antialias = false;  // les Resize filtrent avant d'échantillonner (opset 18, C04-02)
  bool pair_name_wrong = false;
  std::string rename_node;  // un nœud du câblage renommé (absent du graphe)
  std::string scale_node;   // un nœud dont la première constante est changée en 3,0
  bool drop_fourth_block = true;
  // Grille des GridSample tirée directement d'un nœud au lieu de « <tenseur>/cast32 » : son type et, pour un
  // Cast, le type visé (1 FLOAT, 10 FLOAT16). Vide : le câblage du graphe converti en FP16.
  std::string grid_op;
  std::int64_t grid_to = 1;
};

Bytes fake_drba(const Edit& e) {
  DrbaExpectedWiring wiring = drba_expected_wiring(e.tail);
  Bytes graph;
  const auto add = [&](const Bytes& n) { delimited(graph, 1, n); };
  for (DrbaExpectedConstant& c : wiring.constants) {
    if (c.node == e.scale_node) c.values.assign(c.values.size(), 3.0);
  }
  // Les constantes : un nœud Constant par entrée exigée, nommée d'après le nœud et le rang.
  const auto constant_name = [](const std::string& node_name, std::size_t input) {
    return std::format("{}/c{}", node_name, input);
  };
  for (const DrbaExpectedConstant& c : wiring.constants) {
    const std::string name = constant_name(c.node, c.input);
    add(node(name, "Constant", {}, {name},
             {Attr{.name = "value",
                   .tensor = tensor("", 1, static_cast<std::int64_t>(c.values.size()), floats(c.values))}}));
  }
  for (const DrbaExpectedNode& n : wiring.nodes) {
    std::vector<std::string> inputs = n.inputs;
    for (const DrbaExpectedConstant& c : wiring.constants) {
      if (c.node != n.name) continue;
      if (inputs.size() <= c.input) inputs.resize(c.input + 1);
      inputs[c.input] = constant_name(c.node, c.input);
    }
    std::vector<Attr> attrs;
    if (n.op == "Resize") {
      attrs = {{.name = "mode", .str = "linear", .is_text = true},
               {.name = "coordinate_transformation_mode", .str = "half_pixel", .is_text = true}};
      if (e.antialias) attrs.push_back({.name = "antialias", .num = 1});
      inputs.resize(3);
      inputs[1].clear();
    } else if (n.op == "GridSample") {
      attrs = {{.name = "align_corners", .num = e.align_corners},
               {.name = "mode", .str = "bilinear", .is_text = true},
               {.name = "padding_mode", .str = "border", .is_text = true}};
      inputs.resize(2);
    } else if (n.op == "DepthToSpace") {
      attrs = {{.name = "blocksize", .num = 2}, {.name = "mode", .str = "CRD", .is_text = true}};
    }
    for (std::string& i : inputs) {
      if (i.empty() && n.op != "Resize") i = "w";
    }
    if (!e.encoder_weights.empty() && n.name.starts_with("/encode/") &&
        (n.op == "Conv" || n.op == "ConvTranspose")) {
      inputs.resize(2, "w");  // le poids de la couche (absent du graphe par défaut : l'empreinte reste)
      if (n.name == "/encode/cnn3_2/ConvTranspose") inputs[1] = e.encoder_weights;
    }
    if (n.op == "GridSample" && !e.grid_op.empty() && inputs[1].ends_with("/cast32")) {
      // Le DistilDRBA republié (A03-18) : la grille sort d'un Cast vers FP32, sans « /cast32 ».
      inputs[1].resize(inputs[1].size() - std::string_view("/cast32").size());
      std::vector<Attr> to;
      if (e.grid_op == "Cast") to = {{.name = "to", .num = e.grid_to}};
      add(node(inputs[1].substr(0, inputs[1].size() - std::string_view("_output_0").size()), e.grid_op, {"w"},
               {inputs[1]}, to));
    }
    const std::string name = n.name == e.rename_node ? n.name + "_renomme" : n.name;
    add(node(name, n.op, inputs, {std::format("{}_output_0", n.name)}, attrs));
  }
  if (e.extra_resize) {
    add(node("/Resize_extra", "Resize", {"w", "", "w"}, {"/Resize_extra_output_0"},
             {{.name = "mode", .str = "linear", .is_text = true},
              {.name = "coordinate_transformation_mode", .str = "half_pixel", .is_text = true}}));
  }
  delimited(graph, 2, text("fake"));
  delimited(graph, 5, tensor("w", 1, 1, floats({0.0})));
  if (!e.encoder_weights.empty()) {
    delimited(graph, 5, tensor("w_twin", 1, 1, floats({0.0})));  // mêmes octets sous un autre nom
    delimited(graph, 5, tensor("w_alt", 1, 1, floats({0.5})));
  }
  delimited(graph, 11, value_info(e.pair_name_wrong ? "autre" : "pair01", 10, {1, 7, -1, -1}));
  delimited(graph, 11, value_info("pair12", 10, {1, 7, -1, -1}));
  delimited(graph, 12, value_info("out", 10, {1, 3, -1, -1}));
  Bytes out;
  integer(out, 1, 8);
  delimited(out, 7, graph);
  Bytes opset;
  integer(opset, 2, 17);
  delimited(out, 8, opset);
  return out;
}

TEST_CASE("Un graphe à la structure de DistilDRBA se reconnaît et se coupe", "[onnx][onnx][drba_fused]") {
  for (const int tail : {4, 8}) {
    INFO("réduction " << tail);
    Edit edit;
    edit.tail = tail;
    const Bytes model = fake_drba(edit);
    const auto split = analyze_drba(model);
    REQUIRE(split);
    CHECK(split->plan.tail == tail);
    CHECK(split->encode_input == "/Resize_output_0/cast16");
    CHECK(split->encode_output == "/encode/cnn3/ConvTranspose_output_0");
    CHECK(split->block_input[0] == "/Concat_output_0");
    CHECK(split->block_input[1] == "/block1/Concat_output_0");
    CHECK(split->block_input[2] == "/block2/Concat_output_0");
    CHECK(split->block_output[2] == "/block2/lastconv/lastconv.0/ConvTranspose_output_0");

    // Une taille multiple de 2 s_0 (32 ou 64) se coupe ; l'encodeur prend le lot de trois images réduites de
    // t.
    const int h = tail == 4 ? 128 : 256;
    const int w = tail == 4 ? 192 : 256;
    const auto pieces = split_drba(model, *split, h, w);
    REQUIRE(pieces);
    REQUIRE(pieces->size() == 4);
    CHECK((*pieces)[0].name == "encode");
    CHECK((*pieces)[3].name == "bloc2");
    const auto encode = scan_onnx((*pieces)[0].model);
    REQUIRE(encode);
    REQUIRE(encode->inputs.size() == 1);
    CHECK(encode->inputs[0].dims == std::vector<std::int64_t>{3, 3, h / tail, w / tail});
    const auto block1 = scan_onnx((*pieces)[2].model);  // 109 canaux à 1/(2 t)
    REQUIRE(block1);
    CHECK(block1->inputs[0].name == "/block1/Concat_output_0");
    CHECK(block1->inputs[0].dims == std::vector<std::int64_t>{1, 109, h / (2 * tail), w / (2 * tail)});
    const auto block0 = scan_onnx((*pieces)[1].model);  // 58 canaux à 1/(4 t)
    REQUIRE(block0);
    CHECK(block0->inputs[0].dims == std::vector<std::int64_t>{1, 58, h / (4 * tail), w / (4 * tail)});
    // Une taille que les noyaux ne prennent pas : refusée avant toute coupe.
    CHECK(test::refusal(split_drba(model, *split, h + 8, w)) == RefusalCode::ShapeInvalid);
  }
}

TEST_CASE("Un DistilDRBA aux grilles calculées en FP32 se reconnaît (A03-18)", "[onnx][onnx][drba_fused]") {
  Edit fp32;
  fp32.grid_op = "Cast";
  const auto split = analyze_drba(fake_drba(fp32));
  REQUIRE(split);
  CHECK(split->plan.tail == 4);
  // La grille doit bien être en FP32 : un Cast vers FP16, ou un autre nœud, n'est pas le même graphe.
  Edit half = fp32;
  half.grid_to = 10;
  CHECK(test::refusal(analyze_drba(fake_drba(half))) == RefusalCode::FieldMissing);
  Edit other;
  other.grid_op = "Identity";
  CHECK(test::refusal(analyze_drba(fake_drba(other))) == RefusalCode::FieldMissing);
}

TEST_CASE("DistilDRBA « mouvement » sort le flot et le masque du warp final", "[onnx][onnx][drba_fused]") {
  const Bytes original = fake_drba({});
  const auto derived = with_drba_motion_outputs(original);
  REQUIRE(derived);
  CHECK(*derived != original);
  // Les nœuds restent : la structure se reconnaît encore, et refaire la dérivation ne change plus rien.
  CHECK(analyze_drba(*derived));
  const auto again = with_drba_motion_outputs(*derived);
  REQUIRE(again);
  CHECK(*again == *derived);
  const Bytes broken{std::byte{0x3a}, std::byte{0xff}};
  CHECK_FALSE(with_drba_motion_outputs(broken));
}

TEST_CASE("Un graphe qui s'écarte de DistilDRBA n'est pas coupé", "[onnx][onnx][drba_fused]") {
  Edit grid;
  grid.align_corners = 0;
  CHECK(test::refusal(analyze_drba(fake_drba(grid))) == RefusalCode::FieldMissing);
  Edit extra;
  extra.extra_resize = true;
  CHECK(test::refusal(analyze_drba(fake_drba(extra))) == RefusalCode::FieldMissing);
  Edit renamed;
  renamed.rename_node = "/GridSample_5";
  CHECK(test::refusal(analyze_drba(fake_drba(renamed))) == RefusalCode::FieldMissing);
  // Une échelle fausse sur le flot du bloc 1, un Resize d'entrée d'une autre réduction, un temps mal doublé.
  for (const char* wrong : {"/Mul_7", "/Resize_14", "/Mul_59", "/Slice_16", "/Clip"}) {
    INFO(wrong);
    Edit edit;
    edit.scale_node = wrong;
    CHECK(test::refusal(analyze_drba(fake_drba(edit))) == RefusalCode::FieldMissing);
  }
  Edit pair;
  pair.pair_name_wrong = true;
  CHECK(test::refusal(analyze_drba(fake_drba(pair))) == RefusalCode::InputMismatch);
  Edit tail;
  tail.tail = 6;  // une réduction que les noyaux ne font pas
  CHECK_FALSE(analyze_drba(fake_drba(tail)).has_value());
  const Bytes broken{std::byte{0x3a}, std::byte{0xff}};
  CHECK_FALSE(analyze_drba(broken).has_value());
}

TEST_CASE("Le manifeste d'un DistilDRBA fusionné s'écrit, se relit et refuse l'inattendu",
          "[onnx][drba_fused]") {
  DrbaFusedManifest manifest{.height = 192,
                             .width = 320,
                             .plan = {.tail = 4},
                             .pieces = {"a-encode.onnx", "a-bloc0.onnx", "a-bloc1.onnx", "a-bloc2.onnx"}};
  const auto parsed = parse_drba_manifest(format_drba_manifest(manifest));
  REQUIRE(parsed);
  CHECK(parsed->height == 192);
  CHECK(parsed->width == 320);
  CHECK(parsed->plan == manifest.plan);
  CHECK(parsed->pieces == manifest.pieces);
  CHECK(parsed->sizes.empty());  // un manifeste d'avant les tailles se lit encore
  manifest.sizes = {10, 20, 30, 40};
  const auto sized = parse_drba_manifest(format_drba_manifest(manifest));
  REQUIRE(sized);
  CHECK(sized->sizes == manifest.sizes);
  manifest.sizes.pop_back();  // autant de tailles que de morceaux, ou aucune
  CHECK_FALSE(parse_drba_manifest(format_drba_manifest(manifest)));
  manifest.sizes.clear();
  CHECK(is_drba_fused_manifest("x/y.drbafused"));
  CHECK_FALSE(is_drba_fused_manifest("x/y.rifefused"));
  CHECK_FALSE(is_drba_fused_manifest("x/y.onnx"));

  // Un morceau hors du dossier, un nombre de morceaux faux, une taille ou une réduction que les noyaux
  // refusent.
  DrbaFusedManifest escaping = manifest;
  escaping.pieces[2] = "../autre.onnx";
  CHECK_FALSE(parse_drba_manifest(format_drba_manifest(escaping)));
  DrbaFusedManifest short_list = manifest;
  short_list.pieces.pop_back();
  CHECK_FALSE(parse_drba_manifest(format_drba_manifest(short_list)));
  DrbaFusedManifest odd_size = manifest;
  odd_size.height = 100;
  CHECK_FALSE(parse_drba_manifest(format_drba_manifest(odd_size)));
  DrbaFusedManifest odd_tail = manifest;
  odd_tail.plan.tail = 5;
  CHECK_FALSE(parse_drba_manifest(format_drba_manifest(odd_tail)));
  // La réduction 8 (flot à l'échelle 0,5) veut un multiple de 64.
  DrbaFusedManifest wide = manifest;
  wide.plan.tail = 8;
  wide.height = 160;  // multiple de 32, pas de 64
  CHECK_FALSE(parse_drba_manifest(format_drba_manifest(wide)));
  wide.height = 128;  // 128 = 2 × 64
  wide.width = 320;
  CHECK(parse_drba_manifest(format_drba_manifest(wide)));
  CHECK_FALSE(parse_drba_manifest("kirari-drba-fused 2\nsize 192 320\ntail 4\n"));
  CHECK_FALSE(parse_drba_manifest(""));
  CHECK_FALSE(parse_drba_manifest("kirari-drba-fused 1\ninconnu 1\n"));
}

TEST_CASE("La dérivation écrit quatre morceaux et leur manifeste une fois, puis les relit",
          "[onnx][drba_fused]") {
  namespace fs = std::filesystem;
  const fs::path dir = kirari::test::scratch_root() / "kirari-drba-split-test";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const Bytes model = fake_drba(Edit{});
  const fs::path source = dir / "fake_drba.onnx";
  {
    std::ofstream out(source, std::ios::binary);
    out.write(reinterpret_cast<const char*>(model.data()), static_cast<std::streamsize>(model.size()));
  }
  const fs::path folder = dir / "modeles";
  const auto manifest = derive_drba_fused(source, folder, 128, 192);
  REQUIRE(manifest);
  CHECK(manifest->extension() == ".drbafused");
  CHECK(manifest->filename().string().find("fusion2-128x192") != std::string::npos);
  // Lu puis refermé : sous Windows, un fichier resté ouvert ne se remplace pas (la dérivation réécrit le
  // manifeste).
  std::string content;
  {
    std::ifstream text(*manifest);
    content.assign(std::istreambuf_iterator<char>(text), std::istreambuf_iterator<char>());
  }
  const auto parsed = parse_drba_manifest(content);
  REQUIRE(parsed);
  REQUIRE(parsed->pieces.size() == 4);
  for (const std::string& piece : parsed->pieces) CHECK(fs::file_size(folder / piece) > 0);
  // Une seconde dérivation relit : les morceaux ne sont pas réécrits.
  const auto stamp = fs::last_write_time(folder / parsed->pieces[1]);
  const auto again = derive_drba_fused(source, folder, 128, 192);
  REQUIRE(again);
  CHECK(*again == *manifest);
  // Entre parenthèses : Catch ne cherche pas à écrire les durées (libc++ : __int128, ambigu).
  CHECK((fs::last_write_time(folder / parsed->pieces[1]) == stamp));
  // Un morceau perdu : la dérivation le refait au lieu de rendre un manifeste qui ment.
  fs::remove(folder / parsed->pieces[2]);
  REQUIRE(derive_drba_fused(source, folder, 128, 192));
  CHECK(fs::file_size(folder / parsed->pieces[2]) > 0);
  // Un morceau tronqué depuis (disque, antivirus) est réécrit à la dérivation suivante (B04-02).
  REQUIRE(parsed->sizes.size() == parsed->pieces.size());
  const auto whole = fs::file_size(folder / parsed->pieces[1]);
  CHECK(whole == parsed->sizes[1]);
  fs::resize_file(folder / parsed->pieces[1], whole / 2);
  REQUIRE(derive_drba_fused(source, folder, 128, 192));
  CHECK(fs::file_size(folder / parsed->pieces[1]) == whole);
  // Une taille que les noyaux ne prennent pas : refusée, rien d'écrit pour elle.
  const auto odd = derive_drba_fused(source, folder, 100, 192);
  REQUIRE_FALSE(odd);
  REQUIRE(test::refusal(odd) == RefusalCode::ShapeInvalid);
  // Un modèle qui n'est pas un DistilDRBA reconnu : refusé, pour que la lecture garde le moteur entier.
  Edit other;
  other.align_corners = 0;
  const Bytes strange = fake_drba(other);
  const fs::path strange_file = dir / "etrange.onnx";
  {
    std::ofstream out(strange_file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(strange.data()), static_cast<std::streamsize>(strange.size()));
  }
  const auto refused = derive_drba_fused(strange_file, folder, 128, 192);
  REQUIRE_FALSE(refused);
  REQUIRE(test::refusal(refused) == RefusalCode::FieldMissing);
  CHECK_FALSE(derive_drba_fused(dir / "absent.onnx", folder, 128, 192));
  std::error_code ignored;
  fs::remove_all(dir, ignored);
}

// Les vrais modèles du lecteur, quand ils sont sur la machine (KIRARI_DRBA_MODEL_DIR) : DistilDRBA v2 lite,
// réduction 4 (distil_drba_v2_lite.onnx) ou 8 (distil_drba_v2_lite_s05.onnx, flot à l'échelle 0,5).
TEST_CASE("Les DistilDRBA du catalogue se coupent en quatre morceaux", "[onnx][onnx][drba_fused]") {
  const std::filesystem::path dir = KIRARI_DRBA_MODEL_DIR;
  struct Known {
    std::string_view file;
    int tail;
    int height;
    int width;
  };
  const std::vector<Known> known{{"distil_drba_v2_lite.onnx", 4, 192, 320},
                                 {"distil_drba_v2_lite_s05.onnx", 8, 256, 384}};
  bool any = false;
  for (const Known& each : known) {
    const std::filesystem::path path = dir / each.file;
    if (dir.empty() || !std::filesystem::is_regular_file(path)) continue;
    any = true;
    INFO(path.string());
    const auto bytes = read_onnx_bytes(path);
    REQUIRE(bytes);
    const auto split = analyze_drba(*bytes);
    if (!split) FAIL(split.error().detail);
    CHECK(split->plan.tail == each.tail);
    const auto pieces = split_drba(*bytes, *split, each.height, each.width);
    REQUIRE(pieces);
    REQUIRE(pieces->size() == 4);
    std::size_t nodes = 0;
    for (const DrbaPiece& piece : *pieces) {
      const auto graph = read_onnx_graph(piece.model);
      REQUIRE(graph);
      nodes += graph->nodes.size();
      for (const OnnxFullNode& n : graph->nodes) {
        // Aucune opération pleine résolution dans les morceaux : tout cela est refait par les noyaux.
        CHECK(n.op_type != "GridSample");
        CHECK(n.op_type != "Resize");
        CHECK(n.op_type != "DepthToSpace");
        CHECK(n.op_type != "Slice");
      }
    }
    CHECK(nodes > 60);
  }
  if (!any) SKIP("modèles DistilDRBA du lecteur absents (KIRARI_DRBA_MODEL_DIR)");
}

// A04-07 : un morceau dérivé déjà présent n'est jamais réécrit tant que kDrbaFusedDerivation ne change pas.
// Ce test hache les morceaux d'un graphe fabriqué : si la découpe produit autre chose (extract_subgraph,
// l'analyse, value_info), il échoue jusqu'à ce que kDrbaFusedDerivation monte, et l'empreinte attendue avec.
// Sans cela, une installation existante garderait les anciens morceaux et une neuve aurait les nouveaux.
TEST_CASE("Les morceaux DistilDRBA ne changent pas sans que leur version monte (A04-07)",
          "[onnx][drba_fused]") {
  namespace fs = std::filesystem;
  const fs::path dir = kirari::test::scratch_root() / "kirari-drba-empreinte";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const Bytes model = fake_drba(Edit{});
  const fs::path source = dir / "modele.onnx";
  {
    std::ofstream out(source, std::ios::binary);
    out.write(reinterpret_cast<const char*>(model.data()), static_cast<std::streamsize>(model.size()));
  }
  const auto manifest = derive_drba_fused(source, dir / "modeles", 128, 192);
  REQUIRE(manifest);
  std::string content;
  {
    std::ifstream text(*manifest);
    content.assign(std::istreambuf_iterator<char>(text), std::istreambuf_iterator<char>());
  }
  const auto parsed = parse_drba_manifest(content);
  REQUIRE(parsed);
  std::string hashes;
  for (const std::string& piece : parsed->pieces) {
    const auto sha = kirari::onnx::sha256_file(manifest->parent_path() / piece);
    REQUIRE(sha);
    hashes += *sha;
  }
  const std::string fingerprint = kirari::onnx::sha256_hex(hashes);
  INFO("empreinte des morceaux : " << fingerprint);
  CHECK(std::string(kDrbaFusedDerivation) == "fusion2");
  CHECK(fingerprint == "431dd79645f898ebb89194c9d069bd11b9436241bd3382cd7f605594fa1c3a23");
  std::error_code ignored;
  fs::remove_all(dir, ignored);
}

TEST_CASE("C04-02 : un Resize avec antialias est refusé (DistilDRBA)", "[onnx][drba_fused]") {
  REQUIRE(analyze_drba(fake_drba(Edit{})).has_value());
  Edit filtered;
  filtered.antialias = true;
  CHECK_FALSE(analyze_drba(fake_drba(filtered)).has_value());
}

TEST_CASE("C04-05 : les trois encodeurs de DistilDRBA doivent partager leurs poids", "[onnx][drba_fused]") {
  Edit same;
  same.encoder_weights = "w";
  REQUIRE(analyze_drba(fake_drba(same)).has_value());
  Edit twin;
  twin.encoder_weights = "w_twin";  // un autre nom, les mêmes poids : reconnu
  CHECK(analyze_drba(fake_drba(twin)).has_value());
  Edit distinct;
  distinct.encoder_weights = "w_alt";
  CHECK(test::refusal(analyze_drba(fake_drba(distinct))) == RefusalCode::FieldMissing);
}

TEST_CASE("C04-04 : le mode mouvement exige le câblage de DistilDRBA", "[onnx][drba_fused]") {
  Edit renamed;
  renamed.rename_node = "/Mul_59";
  CHECK_FALSE(with_drba_motion_outputs(fake_drba(renamed)).has_value());
}

TEST_CASE("C04-08 : un nom de morceau avec « : » est refusé dans un manifeste", "[onnx][drba_fused]") {
  DrbaFusedManifest manifest{.height = 64, .width = 64, .plan = {.tail = 4}};
  manifest.pieces = {"a.onnx", "b.onnx", "c.onnx", "d.onnx"};
  CHECK(parse_drba_manifest(format_drba_manifest(manifest)).has_value());
  manifest.pieces[1] = "C:b.onnx";
  CHECK_FALSE(parse_drba_manifest(format_drba_manifest(manifest)).has_value());
  manifest.pieces[1] = "b.onnx:flux";
  CHECK_FALSE(parse_drba_manifest(format_drba_manifest(manifest)).has_value());
}

TEST_CASE("C04-06 : les empreintes des morceaux se relisent dans le manifeste", "[onnx][drba_fused]") {
  DrbaFusedManifest manifest{.height = 64, .width = 64, .plan = {.tail = 4}};
  manifest.pieces = {"a.onnx", "b.onnx", "c.onnx", "d.onnx"};
  manifest.sizes = {1, 2, 3, 4};
  manifest.digests.assign(4, std::string(64, 'a'));
  const auto parsed = parse_drba_manifest(format_drba_manifest(manifest));
  REQUIRE(parsed);
  CHECK(parsed->digests == manifest.digests);
  manifest.digests.pop_back();
  CHECK_FALSE(parse_drba_manifest(format_drba_manifest(manifest)).has_value());
  manifest.digests.assign(4, "pas-un-sha");
  CHECK_FALSE(parse_drba_manifest(format_drba_manifest(manifest)).has_value());
}

}  // namespace
}  // namespace kirari::onnx
