// Les poids du SPAN lus dans son ONNX : refus des autres réseaux, rangement des poids.
#include "gpu/span_fp8/onnx_weights.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/ref/half.h"

namespace kirari::gpu::span_fp8 {
namespace {

using kirari::lower::onnx::Attribute;
using kirari::lower::onnx::AttributeType;
using kirari::lower::onnx::Model;
using kirari::lower::onnx::Node;
using kirari::lower::onnx::Tensor;

Tensor tensor(std::string name, std::vector<std::int64_t> dims, float fill = 0.25F) {
  std::size_t count = 1;
  for (const std::int64_t d : dims) count *= static_cast<std::size_t>(d);
  return Tensor{.name = std::move(name),
                .data_type = kirari::lower::onnx::kFloat16,
                .dims = std::move(dims),
                .floats = std::vector<float>(count, fill)};
}

Node node(std::string op, std::vector<std::string> in, std::string out) {
  return Node{
      .name = op + out, .op_type = std::move(op), .inputs = std::move(in), .outputs = {std::move(out)}};
}

// Un SPAN aux poids réguliers (b8f64 par défaut ; b5f48 : channels 48, blocks 5), du graphe que les noyaux
// supposent.
Model synthetic_model(int channels = kChannels, int blocks = kBlocks) {
  Model model;
  auto& g = model.graph;
  const std::int64_t c = channels;
  g.inputs.push_back({.name = "input"});
  g.outputs.push_back({.name = "output"});
  g.initializers.push_back(tensor("conv_1.1.eval_conv.weight", {c, 12, 3, 3}));
  g.initializers.push_back(tensor("conv_1.1.eval_conv.bias", {c}));
  const auto add_conv = [&](const std::string& input, const std::string& base, std::string output, int side) {
    Node conv = node("Conv", {input, base + ".weight", base + ".bias"}, std::move(output));
    const std::int64_t pad = side / 2;
    conv.attributes.push_back({.name = "pads", .type = AttributeType::Ints, .ints = {pad, pad, pad, pad}});
    g.nodes.push_back(std::move(conv));
  };
  std::string x = "/conv_1/conv_1.1/eval_conv/Conv_output_0";
  add_conv("/conv_1/conv_1.0/Reshape_1_output_0", "conv_1.1.eval_conv", x, 3);
  for (int k = 1; k <= blocks; ++k) {
    for (const char* n : {"c1_r", "c2_r", "c3_r"}) {
      g.initializers.push_back(tensor(std::format("block_{}.{}.eval_conv.weight", k, n), {c, c, 3, 3}));
      g.initializers.push_back(tensor(std::format("block_{}.{}.eval_conv.bias", k, n), {c}));
    }
    g.initializers.push_back(tensor(std::format("block_{}.att_conv.weight", k), {c, c, 1, 1}));
    g.initializers.push_back(tensor(std::format("block_{}.att_conv.bias", k), {c}));
    const std::string name = std::format("block_{}", k), prefix = "/" + name;
    const std::string c1 = prefix + "/c1_r/eval_conv/Conv_output_0", r1 = prefix + "/act1/Relu_output_0";
    const std::string c2 = prefix + "/c2_r/eval_conv/Conv_output_0", r2 = prefix + "/act1_1/Relu_output_0";
    const std::string c3 = prefix + "/c3_r/eval_conv/Conv_output_0", sum = prefix + "/Add_output_0";
    const std::string att = prefix + "/att_conv/Conv_output_0", gate = prefix + "/Tanh_output_0";
    add_conv(x, name + ".c1_r.eval_conv", c1, 3);
    g.nodes.push_back(node("Relu", {c1}, r1));
    add_conv(r1, name + ".c2_r.eval_conv", c2, 3);
    g.nodes.push_back(node("Relu", {c2}, r2));
    add_conv(r2, name + ".c3_r.eval_conv", c3, 3);
    add_conv(c3, name + ".att_conv", att, 1);
    g.nodes.push_back(node("Tanh", {att}, gate));
    g.nodes.push_back(node("Add", {x, c3}, sum));
    x = prefix + "/Mul_output_0";
    g.nodes.push_back(node("Mul", {sum, gate}, x));
  }
  g.nodes.push_back(
      node("Concat",
           {"/conv_1/conv_1.1/eval_conv/Conv_output_0", std::format("/block_{}/Mul_output_0", blocks),
            "/block_1/Mul_output_0", std::format("/block_{}/act1/Relu_output_0", blocks)},
           "/Concat_output_0"));
  g.nodes.back().attributes.push_back({.name = "axis", .type = AttributeType::Int, .i = 1});
  add_conv("/Concat_output_0", "conv_cat", "/conv_cat/Conv_output_0", 1);
  g.initializers.push_back(tensor("conv_cat.weight", {c, 4 * c, 1, 1}));
  g.initializers.push_back(tensor("conv_cat.bias", {c}));
  g.initializers.push_back(tensor("to_pixel.eval_conv.weight", {48, c, 3, 3}));
  g.initializers.push_back(tensor("to_pixel.eval_conv.bias", {48}));
  add_conv("/conv_cat/Conv_output_0", "to_pixel.eval_conv", "/to_pixel/eval_conv/Conv_output_0", 3);
  Node transpose = node("Transpose", {"a"}, "/conv_1/conv_1.0/Transpose_output_0");
  transpose.attributes.push_back({.name = "perm", .type = AttributeType::Ints, .ints = {0, 1, 3, 5, 2, 4}});
  g.nodes.push_back(transpose);
  g.nodes.push_back(
      node("Reshape", {"/conv_1/conv_1.0/Transpose_output_0"}, "/conv_1/conv_1.0/Reshape_1_output_0"));
  Node d2s = node("DepthToSpace", {"/to_pixel/eval_conv/Conv_output_0"}, "output");
  d2s.attributes.push_back({.name = "blocksize", .type = AttributeType::Int, .i = 4});
  d2s.attributes.push_back({.name = "mode", .type = AttributeType::String, .s = "CRD"});
  g.nodes.push_back(d2s);
  return model;
}

std::vector<std::byte> read_file(const char* path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  std::vector<std::byte> bytes(static_cast<std::size_t>(file.tellg()));
  file.seekg(0);
  file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  return bytes;
}

}  // namespace

TEST_CASE("un SPAN b8f64 se range comme le paquet le veut", "[span_fp8][onnx]") {
  Model model = synthetic_model();
  // conv_1 : poids (sortie 1, entrée 2, ligne 0, colonne 1) = 0,5 ; le paquet range
  // [sortie][ligne][colonne][entrée] et complète les entrées à 16.
  model.graph.initializers[0].floats[((1 * 12 + 2) * 3 + 0) * 3 + 1] = 0.5F;
  model.graph.initializers[1].floats[5] = -1.5F;
  const auto package = package_from_onnx(model);
  REQUIRE(package);
  CHECK(package->first.weights.size() == std::size_t{64} * 9 * 16);
  CHECK(package->first.weights[((1 * 3 + 0) * 3 + 1) * 16 + 2] == 0x3800);  // 0,5 en demi-précision
  CHECK(package->first.weights[((1 * 3 + 0) * 3 + 1) * 16 + 12] == 0);      // canal de complément
  CHECK(package->first.weights[0] == 0x3400);                               // 0,25
  CHECK(package->first.bias[5] == -1.5F);
  CHECK(package->blocks[7].conv[2].weights.size() == std::size_t{64} * 9 * 64);
  CHECK(package->blocks[3].attention.weights.size() == std::size_t{64} * 64);
  CHECK(package->concat.weights.size() == std::size_t{64} * 256);
  CHECK(package->pixel.bias.size() == 48U);
  // Le paquet qui en sort est valide pour parse() une fois ses échelles posées.
  Package ready = *package;
  ready.scales.fill(0.05F);
  CHECK(parse(serialize(ready)));
}

TEST_CASE("A06-S3 : chaque tenseur d'un b5f48 va à sa place, sans échange ni transposition",
          "[span_fp8][onnx]") {
  Model model = synthetic_model(48, 5);
  const auto find = [&](const std::string& name) -> Tensor& {
    for (Tensor& t : model.graph.initializers)
      if (t.name == name) return t;
    FAIL("tenseur absent : " << name);
    return model.graph.initializers[0];
  };
  // Chaque poids a sa valeur, exacte en demi-précision : un échange de deux convolutions se voit.
  const auto fill_of = [](int block, int conv) { return static_cast<float>(10 * block + conv) / 64.0F; };
  for (int k = 1; k <= 5; ++k) {
    int i = 0;
    for (const char* n : {"c1_r", "c2_r", "c3_r"})
      std::ranges::fill(find(std::format("block_{}.{}.eval_conv.weight", k, n)).floats, fill_of(k, i++));
    std::ranges::fill(find(std::format("block_{}.att_conv.weight", k)).floats, fill_of(k, 3));
  }
  std::ranges::fill(find("conv_cat.weight").floats, fill_of(6, 0));
  std::ranges::fill(find("to_pixel.eval_conv.weight").floats, fill_of(6, 1));
  // Un élément marqué par tenseur, hors diagonale : une transposition l'envoie ailleurs.
  find("block_2.c2_r.eval_conv.weight").floats[((3 * 48 + 7) * 3 + 2) * 3 + 0] = 0.5F;
  find("block_4.att_conv.weight").floats[5 * 48 + 9] = 0.5F;
  find("conv_cat.weight").floats[2 * 192 + 48 + 3] = 0.5F;  // groupe 1 (le dernier bloc), canal 3
  find("to_pixel.eval_conv.weight").floats[((40 * 48 + 10) * 3 + 1) * 3 + 2] = 0.5F;
  find("block_3.c3_r.eval_conv.bias").floats[47] = -2.0F;

  const auto package = package_from_onnx(model);
  REQUIRE(package);
  CHECK(package->real_channels == 48);
  const auto half = [](float v) { return kernels::ref::float_to_half(v); };
  for (std::size_t k = 0; k < 5; ++k) {
    const Block& block = package->blocks[k];
    for (std::size_t i = 0; i < 3; ++i) {
      INFO("bloc " << k + 1 << ", convolution " << i + 1);
      CHECK(block.conv[i].weights[0] == half(fill_of(static_cast<int>(k) + 1, static_cast<int>(i))));
      CHECK(block.conv[i].weights[47] != 0);
      CHECK(block.conv[i].weights[48] == 0);  // entrées complétées de 48 à 64
    }
    CHECK(block.attention.weights[0] == half(fill_of(static_cast<int>(k) + 1, 3)));
  }
  CHECK(package->blocks[0].conv[0].weights[std::size_t{50} * 9 * 64] == 0);  // sorties complétées
  CHECK(package->blocks[1].conv[1].weights[((3 * 3 + 2) * 3 + 0) * 64 + 7] == 0x3800);
  CHECK(package->blocks[1].conv[1].weights[((7 * 3 + 2) * 3 + 0) * 64 + 3] == half(fill_of(2, 1)));
  CHECK(package->blocks[3].attention.weights[5 * 64 + 9] == 0x3800);
  CHECK(package->blocks[3].attention.weights[9 * 64 + 5] == half(fill_of(4, 3)));
  // conv_cat : la colonne s·48 + j va en s·64 + j.
  CHECK(package->concat.weights[0] == half(fill_of(6, 0)));
  CHECK(package->concat.weights[2 * 256 + 64 + 3] == 0x3800);
  CHECK(package->concat.weights[2 * 256 + 51] == 0);
  CHECK(package->concat.weights[2 * 256 + 48] == 0);
  CHECK(package->pixel.weights[0] == half(fill_of(6, 1)));
  CHECK(package->pixel.weights[((40 * 3 + 1) * 3 + 2) * 64 + 10] == 0x3800);
  CHECK(package->blocks[2].conv[2].bias[47] == -2.0F);
  CHECK(package->blocks[2].conv[2].bias.size() == 64U);
  CHECK(package->blocks[2].conv[2].bias[48] == 0.0F);
}

TEST_CASE("un SPAN de forme inconnue est refusé avant tout calcul", "[span_fp8][onnx]") {
  const auto narrow = package_from_onnx(synthetic_model(32));
  REQUIRE_FALSE(narrow);
  CHECK(narrow.error().code == RefusalCode::FormatUnsupported);
  CHECK(narrow.error().detail.find("48 ou 64 canaux") != std::string::npos);

  Model not_span;
  not_span.graph.inputs.push_back({.name = "input"});
  not_span.graph.outputs.push_back({.name = "output"});
  CHECK_FALSE(package_from_onnx(not_span));

  Model holed = synthetic_model();
  std::erase_if(holed.graph.initializers, [](const Tensor& t) { return t.name.starts_with("block_3."); });
  const auto seven = package_from_onnx(holed);
  REQUIRE_FALSE(seven);
  CHECK(seven.error().detail.find("7 blocs") != std::string::npos);

  Model wrong_shape = synthetic_model();
  for (Tensor& t : wrong_shape.graph.initializers)
    if (t.name == "block_2.c2_r.eval_conv.weight") t = tensor(t.name, {64, 32, 3, 3});
  CHECK_FALSE(package_from_onnx(wrong_shape));
}

TEST_CASE("un graphe dont le dégroupage ou le DepthToSpace diffèrent est refusé", "[span_fp8][onnx]") {
  Model wrong_perm = synthetic_model();
  for (Node& n : wrong_perm.graph.nodes)
    if (n.op_type == "Transpose") n.attributes[0].ints = {0, 1, 2, 4, 3, 5};
  const auto perm = package_from_onnx(wrong_perm);
  REQUIRE_FALSE(perm);
  CHECK(perm.error().detail.find("dégroupage") != std::string::npos);

  Model wrong_mode = synthetic_model();
  for (Node& n : wrong_mode.graph.nodes)
    if (n.op_type == "DepthToSpace") n.attributes[1].s = "DCR";
  CHECK_FALSE(package_from_onnx(wrong_mode));

  Model missing = synthetic_model();
  std::erase_if(missing.graph.nodes,
                [](const Node& n) { return n.outputs[0] == "/block_5/act1_1/Relu_output_0"; });
  const auto absent = package_from_onnx(missing);
  REQUIRE_FALSE(absent);
  CHECK(absent.error().detail.find("/block_5/act1_1/Relu_output_0") != std::string::npos);
}

TEST_CASE("le paquet ne remplace pas un bloc de calcul différent de SPAN", "[span_fp8][onnx]") {
  Model dilated = synthetic_model();
  for (Node& n : dilated.graph.nodes) {
    if (n.outputs[0] != "/block_2/c1_r/eval_conv/Conv_output_0") continue;
    n.attributes[0].ints = {2, 2, 2, 2};  // la taille de la sortie reste identique
    n.attributes.push_back({.name = "dilations", .type = AttributeType::Ints, .ints = {2, 2}});
  }
  const auto refused = package_from_onnx(dilated);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().detail.find("block_2") != std::string::npos);

  Model changed_activation = synthetic_model();
  for (Node& n : changed_activation.graph.nodes)
    if (n.outputs[0] == "/block_3/act1/Relu_output_0") n.op_type = "LeakyRelu";
  CHECK_FALSE(package_from_onnx(changed_activation));

  Model changed_output = synthetic_model();
  changed_output.graph.nodes.push_back(node("Neg", {"output"}, "negative"));
  changed_output.graph.outputs[0].name = "negative";
  CHECK_FALSE(package_from_onnx(changed_output));

  Model default_domain = synthetic_model();
  for (Node& n : default_domain.graph.nodes) n.domain = "ai.onnx";
  CHECK(package_from_onnx(default_domain));
}

TEST_CASE("un SPAN à un seul bloc est refusé à la lecture, comme par les noyaux (A02-10)",
          "[span_fp8][onnx]") {
  CHECK_FALSE(package_from_onnx(synthetic_model(kChannels, 1)));
  CHECK(package_from_onnx(synthetic_model(kChannels, 2)));
}

TEST_CASE("un SPAN b5f48 se range en 64 canaux remplis de zéros (3.2b)", "[span_fp8][onnx]") {
  Model model = synthetic_model(48, 5);
  // conv_cat : chaque colonne porte son numéro, pour suivre où elle est rangée.
  for (Tensor& t : model.graph.initializers) {
    if (t.name != "conv_cat.weight") continue;
    for (std::size_t o = 0; o < 48; ++o)
      for (std::size_t i = 0; i < 192; ++i) t.floats[o * 192 + i] = static_cast<float>(i + 1);
  }
  const auto package = package_from_onnx(model);
  REQUIRE(package);
  CHECK(package->blocks.size() == 5U);
  CHECK(package->real_channels == 48);
  CHECK(package->first.weights.size() == std::size_t{64} * 9 * 16);
  CHECK(package->blocks[4].conv[1].weights.size() == std::size_t{64} * 9 * 64);
  CHECK(package->blocks[4].attention.weights.size() == std::size_t{64} * 64);
  CHECK(package->blocks[0].conv[0].bias.size() == 64U);
  CHECK(package->blocks[0].conv[0].bias[47] == 0.25F);
  CHECK(package->blocks[0].conv[0].bias[48] == 0.0F);
  CHECK(package->pixel.weights.size() == std::size_t{48} * 9 * 64);
  REQUIRE(package->concat.weights.size() == std::size_t{64} * 256);
  // La colonne s·48 + j du modèle va en s·64 + j ; les colonnes ajoutées et les sorties ajoutées sont nulles.
  const auto at = [&](std::size_t o, std::size_t i) {
    return kernels::ref::half_to_float(package->concat.weights[o * 256 + i]);
  };
  for (std::size_t s = 0; s < 4; ++s) {
    CHECK(at(0, s * 64 + 0) == static_cast<float>(s * 48 + 1));
    CHECK(at(7, s * 64 + 47) == static_cast<float>(s * 48 + 48));
    CHECK(at(0, s * 64 + 48) == 0.0F);
    CHECK(at(0, s * 64 + 63) == 0.0F);
  }
  CHECK(at(48, 0) == 0.0F);
  // Une sortie de bloc 3×3 ajoutée (48 à 63) n'a que des poids nuls, une entrée ajoutée aussi.
  const std::vector<std::uint16_t>& w = package->blocks[2].conv[2].weights;
  CHECK(w[(48 * 9) * 64] == 0);
  CHECK(w[47] != 0);
  CHECK(w[48] == 0);
  // Il se sérialise en version 2 et se relit à l'identique.
  Package ready = *package;
  ready.scales.fill(0.05F);
  const auto back = parse(serialize(ready));
  REQUIRE(back);
  CHECK(back->blocks.size() == 5U);
  CHECK(back->real_channels == 48);
  CHECK(back->concat.weights == package->concat.weights);
}

TEST_CASE("le Concat de conv_cat doit avoir l'ordre des tranches des noyaux (3.2a)", "[span_fp8][onnx]") {
  Model swapped = synthetic_model();
  for (Node& n : swapped.graph.nodes)
    if (n.op_type == "Concat") std::swap(n.inputs[1], n.inputs[2]);
  const auto refused = package_from_onnx(swapped);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().detail.find("Concat de conv_cat") != std::string::npos);

  // Une entrée lue à travers un Identity reste la même.
  Model identity = synthetic_model();
  for (Node& n : identity.graph.nodes)
    if (n.op_type == "Concat") n.inputs[2] = "/block_1/Identity_output_0";
  identity.graph.nodes.push_back(node("Identity", {"/block_1/Mul_output_0"}, "/block_1/Identity_output_0"));
  CHECK(package_from_onnx(identity));

  Model no_concat = synthetic_model();
  std::erase_if(no_concat.graph.nodes, [](const Node& n) { return n.op_type == "Concat"; });
  CHECK_FALSE(package_from_onnx(no_concat));
}

TEST_CASE("structure du SPAN b5f48, lue sur son ONNX", "[.span_b5f48][span_fp8][onnx]") {
  // Étape 3.2a : ce que le b5f48 change (canaux, blocs, att_conv, entrées du Concat), imprimé pour le plan.
  const std::string path = KIRARI_SPAN_B5F48_MODEL;
  if (path.empty() || !std::filesystem::exists(path))
    SKIP("-DKIRARI_SPAN_B5F48_MODEL=… (SPAN b5f48 d'AnimeJaNai)");
  const std::vector<std::byte> bytes = read_file(path.c_str());
  const auto model = kirari::lower::onnx::read_onnx(bytes);
  REQUIRE(model);
  for (const Tensor& t : model->graph.initializers) {
    std::string dims;
    for (const std::int64_t d : t.dims) dims += std::format("{} ", d);
    if (t.name.find("block_") == std::string::npos || t.name.find("block_1.") != std::string::npos)
      WARN(t.name << " : " << dims);
  }
  int blocks = 0;
  for (const Tensor& t : model->graph.initializers)
    if (t.name.ends_with(".att_conv.weight")) ++blocks;
  WARN("att_conv : " << blocks << " blocs");
  for (const Node& n : model->graph.nodes) {
    if (n.op_type != "Concat") continue;
    std::string inputs;
    for (const std::string& in : n.inputs) inputs += in + "  ";
    WARN("Concat " << n.outputs[0] << " <- " << inputs);
  }
  const auto package = package_from_onnx(*model);
  WARN("package_from_onnx : " << (package ? std::string("pris") : package.error().detail));
}

}  // namespace kirari::gpu::span_fp8
