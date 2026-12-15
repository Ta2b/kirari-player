// Convolutions du moteur de réseaux contre l'interpréteur CPU FP32 : chaque variante candidate
// (directe float, fp16 empaquetée, Winograd, matrices coopératives là où l'appareil les autorise), avec
// groupes, pas, dilatation, marges, épilogues fondus, puis petits graphes façon SPAN et RIFE de
// bout en bout. FP32 : 1e-4 relatif. FP16 : chaque tenseur intermédiaire est arrondi à 2^-11
// près par le GPU et pas par l'interpréteur, d'où kFp16 (net_rig.h).
#include <algorithm>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_float;
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_ints;
using kirari::lower::test::attr_string;
using kirari::lower::test::ModelBuilder;

namespace {

kirari::lower::Graph build(const ModelBuilder& model) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(model.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// Chaque nœud de convolution essaie chacune de ses variantes, les autres gardant la leur.
void check_all_variants(NetRig& rig, const kirari::lower::Graph& graph,
                        std::span<const kirari::lower::NamedValue> inputs, Tolerance tolerance) {
  const std::vector<vk::net::KernelChoice> defaults =
      require_value(vk::net::default_choices(graph, rig.target));
  check_graph(rig, graph, inputs, tolerance, defaults);
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(vk::net::candidates(graph, k, rig.target));
    for (std::size_t c = 1; c < options.size(); ++c) {
      std::vector<vk::net::KernelChoice> choices = defaults;
      choices[k] = options[c];
      std::string tuning;
      for (const std::uint32_t t : options[c].tuning) tuning += " " + std::to_string(t);
      INFO("nœud " << k << " (" << graph.nodes[k].name << ") : " << options[c].variant << tuning);
      check_graph(rig, graph, inputs, tolerance, choices);
    }
    if (options.size() > 1) release_pipelines(rig);
  }
}

struct ConvCase {
  std::int64_t n = 1;
  std::int64_t cin = 5;
  std::int64_t cout = 7;
  std::int64_t h = 9;
  std::int64_t w = 11;
  std::vector<std::int64_t> kernel{3, 3};
  std::vector<kirari::lower::test::ProtoWriter> attrs;
  bool bias = true;
  std::int64_t group = 1;
};

ModelBuilder conv_model(const ConvCase& c, bool half) {
  ModelBuilder m;
  const std::int32_t type = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  m.input("x", {c.n, c.cin, c.h, c.w}, type);
  add_weight(m, "w", {c.cout, c.cin / c.group, c.kernel[0], c.kernel[1]}, half, 11);
  if (c.bias) add_weight(m, "b", {c.cout}, half, 12);
  std::vector<kirari::lower::test::ProtoWriter> attrs = c.attrs;
  attrs.push_back(attr_int("group", c.group));
  kirari::lower::test::ProtoWriter node;
  node.bytes(1, "x").bytes(1, "w");
  if (c.bias) node.bytes(1, "b");
  node.bytes(2, "y").bytes(3, "conv").bytes(4, "Conv");
  for (const auto& a : attrs) node.message(5, a);
  m.graph().message(1, node);
  m.output("y", type);
  return m;
}

// Conv 3x3 + Relu → Conv 3x3 + résiduel → Conv 1x1 + Sigmoid → LeakyRelu : activations
// internes en Nhwc16, épilogues fondus par les passes.
ModelBuilder chain_model(bool half, std::int64_t cin, std::int64_t mid) {
  ModelBuilder m;
  const std::int32_t type = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  m.input("x", {1, cin, 13, 17}, type);
  add_weight(m, "w1", {mid, cin, 3, 3}, half, 21);
  add_weight(m, "b1", {mid}, half, 22);
  add_weight(m, "w2", {mid, mid, 3, 3}, half, 23, 0.1F);
  add_weight(m, "b2", {mid}, half, 24);
  add_weight(m, "w3", {8, mid, 1, 1}, half, 25);
  add_weight(m, "b3", {8}, half, 26);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Add", {"c2", "r1"}, {"s2"});
  m.node("Conv", {"s2", "w3", "b3"}, {"c3"}).node("Sigmoid", {"c3"}, {"g3"});
  m.node("LeakyRelu", {"g3"}, {"y"}, {attr_float("alpha", 0.2F)}).output("y", type);
  return m;
}

}  // namespace

TEST_CASE("Réseau : Conv directe, toutes géométries, toutes variantes", "[vk_backend][net][conv]") {
  NetRig rig = make_net_rig();
  const std::vector<ConvCase> cases{
      {.attrs = {attr_ints("pads", {1, 1, 1, 1})}},
      {.n = 2,
       .cin = 6,
       .cout = 8,
       .h = 12,
       .w = 10,
       .attrs = {attr_ints("strides", {2, 1}), attr_ints("dilations", {2, 2}),
                 attr_ints("pads", {2, 1, 1, 0})},
       .group = 2},
      {.cin = 12, .cout = 20, .kernel = {1, 1}, .bias = false},
      {.cin = 4,
       .cout = 9,
       .h = 7,
       .w = 9,
       .kernel = {4, 4},
       .attrs = {attr_ints("strides", {2, 2}), attr_string("auto_pad", "SAME_UPPER")}},
      {.cin = 6, .cout = 6, .h = 5, .w = 6, .attrs = {attr_ints("pads", {1, 1, 1, 1})}, .group = 6},
      // Découpe de K (V1) : 40 canaux d'entrée en 2 ou 4 tranches, puis 2 groupes de 16 en 2 tranches.
      {.n = 2, .cin = 40, .cout = 12, .h = 6, .w = 7, .attrs = {attr_ints("pads", {1, 1, 1, 1})}},
      {.cin = 32, .cout = 8, .h = 5, .w = 9, .kernel = {1, 1}, .group = 2},
  };
  for (std::size_t k = 0; k < cases.size(); ++k) {
    INFO("cas " << k);
    const kirari::lower::Graph graph = build(conv_model(cases[k], false));
    const ConvCase& c = cases[k];
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F32, {c.n, c.cin, c.h, c.w}, k)}};
    check_all_variants(rig, graph, inputs, kFp32);
  }
}

TEST_CASE("Réseau : Conv découpée sur K, en float16 aussi", "[vk_backend][net][conv][split]") {
  NetRig rig = make_net_rig();
  const ConvCase c{.cin = 48, .cout = 16, .h = 6, .w = 10, .attrs = {attr_ints("pads", {1, 1, 1, 1})}};
  for (const bool half : {false, true}) {
    if (half && !rig.target.f16_storage) SKIP("pas de stockage 16 bits");
    const kirari::lower::Graph graph = build(conv_model(c, half));
    std::size_t splits = 0;
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      for (const auto& option : require_value(vk::net::candidates(graph, k, rig.target)))
        if (option.tuning.size() == 5 && option.tuning[4] > 1) ++splits;
    }
    CHECK(splits >= 2);  // 2 et 4 tranches (48 canaux : 6 par tranche à 8, écartée)
    const auto type = half ? kirari::lower::DataType::F16 : kirari::lower::DataType::F32;
    const std::vector<kirari::lower::NamedValue> inputs{{"x", test_values(type, {c.n, c.cin, c.h, c.w}, 91)}};
    check_all_variants(rig, graph, inputs, half ? kFp16 : kFp32);
  }
}

TEST_CASE("Réseau : chaîne de Conv en Nhwc16 avec épilogues fondus", "[vk_backend][net][conv]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = build(chain_model(false, 5, 16));
  CHECK(std::ranges::count(graph.tensors, kirari::lower::Layout::Nhwc16, &kirari::lower::Tensor::layout) >=
        3);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 5, 13, 17}, 31)}};
  check_all_variants(rig, graph, inputs, kFp32);
}

// mid impair (13) : le dernier canal de Winograd, lu seul.
TEST_CASE("Réseau : Conv en float16, variantes fp16, Winograd et matrices coopératives",
          "[vk_backend][net][conv]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  for (const auto& [cin, mid] : {std::pair<std::int64_t, std::int64_t>{5, 16}, {12, 48}, {16, 20}, {7, 13}}) {
    INFO("cin " << cin << ", mid " << mid);
    const kirari::lower::Graph graph = build(chain_model(true, cin, mid));
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {1, cin, 13, 17}, 32)}};
    check_all_variants(rig, graph, inputs, kFp16);
  }
  if (!rig.target.matrix_units) {
    WARN("matrices coopératives non autorisées sur " << rig.context->caps().device_name
                                                     << " : seule leur non-sélection est vérifiée");
  }
}

// Produits float16 par paires (Target::f16_dot2) en GLSL ordinaire, partout où le fp16 existe : le direct et
// les tuiles redonnent l'interpréteur, canaux impairs, découpe de K, queue scalaire (cin non multiple de 8),
// x en Nchw et groupes (paires lues plan par plan) compris.
TEST_CASE("Réseau : Conv en float16 en produits float16 par paires, toutes variantes",
          "[vk_backend][net][conv]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  rig.target.f16_dot2 = true;
  rig.target.f16_dot2_glsl = true;
  std::size_t direct = 0;
  for (const auto& [cin, mid] : {std::pair<std::int64_t, std::int64_t>{5, 16}, {12, 48}, {16, 20}, {7, 13}}) {
    INFO("cin " << cin << ", mid " << mid);
    const kirari::lower::Graph graph = build(chain_model(true, cin, mid));
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {1, cin, 13, 17}, 33)}};
    const auto choices = require_value(vk::net::default_choices(graph, rig.target));
    for (const vk::net::Dispatch& d : require_value(vk::net::lower(graph, choices, rig.target)).dispatches)
      direct += d.shader == "net_conv_dot2g_f16" ? 1U : 0U;
    check_all_variants(rig, graph, inputs, kFp16);
  }
  CHECK(direct > 0);
  const std::vector<ConvCase> cases{
      {.cin = 48, .cout = 16, .h = 6, .w = 10, .attrs = {attr_ints("pads", {1, 1, 1, 1})}},
      {.n = 2,
       .cin = 6,
       .cout = 8,
       .h = 12,
       .w = 10,
       .attrs = {attr_ints("strides", {2, 1}), attr_ints("dilations", {2, 2}),
                 attr_ints("pads", {2, 1, 1, 0})},
       .group = 2},
      {.cin = 9, .cout = 12, .kernel = {1, 1}, .bias = false}};
  for (const ConvCase& c : cases) {
    INFO("cin " << c.cin << ", groupes " << c.group);
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {c.n, c.cin, c.h, c.w}, 92)}};
    check_all_variants(rig, build(conv_model(c, true)), inputs, kFp16);
  }
}

TEST_CASE("Réseau : ConvTranspose", "[vk_backend][net][conv]") {
  NetRig rig = make_net_rig();
  struct Case {
    std::int64_t cin;
    std::int64_t cout;
    std::int64_t group;
    std::vector<kirari::lower::test::ProtoWriter> attrs;
  };
  const std::vector<Case> cases{
      {6, 4, 1, {attr_ints("strides", {2, 2}), attr_ints("pads", {1, 1, 1, 1})}},
      {6,
       4,
       2,
       {attr_ints("strides", {2, 2}), attr_ints("pads", {1, 1, 1, 1}), attr_ints("output_padding", {1, 0})}},
      {3, 5, 1, {attr_ints("strides", {1, 2}), attr_ints("dilations", {2, 1})}},
  };
  for (std::size_t k = 0; k < cases.size(); ++k) {
    const Case& c = cases[k];
    ModelBuilder m;
    m.input("x", {2, c.cin, 5, 6});
    add_weight(m, "w", {c.cin, c.cout / c.group, 4, 4}, false, 40 + k);
    add_weight(m, "b", {c.cout}, false, 50 + k);
    std::vector<kirari::lower::test::ProtoWriter> attrs = c.attrs;
    attrs.push_back(attr_int("group", c.group));
    kirari::lower::test::ProtoWriter node;
    node.bytes(1, "x").bytes(1, "w").bytes(1, "b").bytes(2, "y").bytes(3, "deconv").bytes(4, "ConvTranspose");
    for (const auto& a : attrs) node.message(5, a);
    m.graph().message(1, node);
    m.output("y");
    INFO("cas " << k);
    const kirari::lower::Graph graph = build(m);
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F32, {2, c.cin, 5, 6}, k)}};
    check_all_variants(rig, graph, inputs, kFp32);
  }
}

// ArtCNN (0.10.2) : une Conv en auto_pad SAME_UPPER suivie d'un DepthToSpace fondu tirait ses marges de la
// sortie réarrangée, deux fois plus grande, et sortait une image fausse sauf un quart.
TEST_CASE("Réseau : Conv en auto_pad SAME suivie d'un DepthToSpace fondu", "[vk_backend][net][conv]") {
  NetRig rig = make_net_rig();
  ModelBuilder m;
  m.input("x", {1, 8, 10, 14}, kirari::lower::onnx::kFloat);
  add_weight(m, "w", {4, 8, 3, 3}, false, 31);
  add_weight(m, "b", {4}, false, 32);
  m.node("Conv", {"x", "w", "b"}, {"c"}, {attr_string("auto_pad", "SAME_UPPER")});
  m.node("DepthToSpace", {"c"}, {"y"}, {attr_int("blocksize", 2), attr_string("mode", "DCR")})
      .output("y", kirari::lower::onnx::kFloat);
  const kirari::lower::Graph graph = build(m);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 8, 10, 14}, 33)}};
  check_all_variants(rig, graph, inputs, kFp32);
}

TEST_CASE("Réseau : graphe façon SPAN de bout en bout", "[vk_backend][net][graph]") {
  NetRig rig = make_net_rig();
  {
    const kirari::lower::Graph graph = build(span_like(false));
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F32, {1, 3, 24, 32}, 81)}};
    check_graph(rig, graph, inputs, kFp32);
  }
  if (!rig.target.f16_storage) SKIP("pas de stockage 16 bits : SPAN en float16 non vérifié");
  const kirari::lower::Graph graph = build(span_like(true));
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 3, 24, 32}, 82)}};
  check_all_variants(rig, graph, inputs, kFp16);
}

// Paires Q/DQ INT8 fusionnées dans les Conv (in_quant, out_quant) : le noyau direct en float arrondit
// comme l'interpréteur, avec résiduel et activation fondus après l'arrondi de sortie.
TEST_CASE("Réseau : Conv à entrée et sortie arrondies en INT8", "[vk_backend][net][conv][int8]") {
  NetRig rig = make_net_rig();
  ModelBuilder m;
  m.input("x", {1, 6, 10, 12});
  add_weight(m, "w1", {8, 6, 3, 3}, false, 71, 0.3F);
  add_weight(m, "b1", {8}, false, 72);
  add_weight(m, "w2", {8, 8, 1, 1}, false, 73, 0.3F);
  m.initializer(kirari::lower::test::tensor_f32("s1", {}, std::vector<float>{0.02F}));
  m.initializer(kirari::lower::test::tensor_f32("s2", {}, std::vector<float>{0.05F}));
  m.node("FakeQuantInt8", {"x", "s1"}, {"xq"});
  m.node("Conv", {"xq", "w1", "b1"}, {"t1"}, {attr_ints("pads", {1, 1, 1, 1})});
  m.node("FakeQuantInt8", {"t1", "s2"}, {"t1q"});
  m.node("Conv", {"t1q", "w2"}, {"t2"});
  m.node("Add", {"t2", "t1q"}, {"sum"});
  m.node("Relu", {"sum"}, {"y"});
  m.output("y");
  const kirari::lower::Graph graph = build(m);
  std::size_t quantized = 0;
  for (const kirari::lower::Node& node : graph.nodes) {
    const auto* attrs = std::get_if<kirari::lower::ConvAttrs>(&node.attrs);
    if (attrs != nullptr && (attrs->in_quant > 0.0F || attrs->out_quant > 0.0F)) ++quantized;
  }
  REQUIRE(quantized == 1);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 6, 10, 12}, 74)}};
  check_all_variants(rig, graph, inputs, kFp32);
}

TEST_CASE("Réseau : graphe façon RIFE de bout en bout", "[vk_backend][net][graph]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = build(rife_like());
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 6, 16, 24}, 91)}};
  check_all_variants(rig, graph, inputs, kFp32);
}

// La mémoire partagée comptée par l'hôte égale celle que déclare net_conv_coopmat.glsl, B partagé ou
// non : 8 sous-groupes, TM = 2 et KC = 32 font 48 Kio tout juste sans B, et le uvec4 de tile_b que
// le noyau déclare quand même les faisait dépasser de 32 octets (perte de l'appareil, Xid 13).
TEST_CASE("Réseau : mémoire partagée de la variante coopmat comme le noyau la déclare",
          "[vk_backend][net][conv]") {
  for (const std::uint32_t subgroups : {1U, 2U, 4U, 8U}) {
    for (const std::uint32_t tm : {1U, 2U, 4U}) {
      for (const std::uint32_t kc : {16U, 32U, 64U}) {
        for (const std::uint32_t tiles : {1U, 3U, 16U}) {
          for (const bool shared_b : {false, true}) {
            const std::uint32_t qa = kc / 8;
            const std::uint32_t abuf = subgroups * tm * 16 * (qa + (qa / 4 + 1) / 2);
            const std::uint32_t bbuf = shared_b ? kc * tiles * 16 / 8 : 1;
            const std::uint32_t declared = (2 * abuf * 16) + (2 * bbuf * 16) + (subgroups * 256 * 4);
            CHECK(vk::net::detail::matrix_shared_bytes(subgroups, tm, kc, shared_b ? tiles * 16 : 0) ==
                  declared);
          }
        }
      }
    }
  }
  CHECK(vk::net::detail::matrix_shared_bytes(8, 2, 32, 0) > 48U * 1024U);
}

// V4, épilogue en registres : proposé à l'autotuner (quatrième réglage à 1) pour une Conv à
// sortie float16 en Nhwc16, jamais en tête ; abaissé, il range le biais en 16 lignes suivies de
// l'identité. Sa justesse sur un vrai GPU à matrices coopératives : check_all_variants plus haut.
TEST_CASE("Réseau : épilogue en registres de la variante coopmat, proposé et rangé",
          "[vk_backend][net][conv]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = build(chain_model(true, 16, 16));
  vk::net::Target target = rig.target;
  target.matrix_units = true;
  target.matrix_first = true;
  target.matrix_f16_acc = false;
  if (target.subgroup_size == 0) target.subgroup_size = 32;
  // La deuxième Conv : entrée et résiduel en Nhwc16 (la première lit l'entrée du graphe).
  std::size_t conv = 0;
  std::vector<vk::net::KernelChoice> options;
  for (std::size_t k = 0, seen = 0; k < graph.nodes.size(); ++k) {
    if (graph.nodes[k].op == kirari::lower::OpKind::Conv && ++seen == 2) {
      conv = k;
      options = require_value(vk::net::candidates(graph, k, target));
      break;
    }
  }
  REQUIRE_FALSE(options.empty());
  CHECK(options.front().variant == "coopmat");
  // Le choix déduit n'est jamais l'épilogue en registres (une petite grille met devant une découpe de K,
  // net/conv_matrix.h : matrix_fill_first).
  CHECK((options.front().tuning.size() < 4 || options.front().tuning[3] == 0));
  const auto direct = std::ranges::find_if(options, [](const vk::net::KernelChoice& c) {
    return c.variant == "coopmat" && c.tuning.size() == 4 && c.tuning[3] == 1;
  });
  REQUIRE(direct != options.end());
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  choices[conv] = *direct;
  const vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
  const auto d =
      std::ranges::find(program.dispatches, static_cast<std::uint32_t>(conv), &vk::net::Dispatch::node);
  REQUIRE(d != program.dispatches.end());
  CHECK(d->shader == "net_conv_coopmat_f16");
  REQUIRE(d->constants.size() == 41U);
  CHECK(d->constants[37] == 1U);  // DIRECT_EPI
  CHECK(d->constants[38] == 0U);  // HALO
  CHECK(d->constants[39] == 0U);  // NTG
  CHECK(d->constants[40] == 1U);  // SPLIT
  REQUIRE(d->bindings[2].kind == vk::net::BindingKind::Blob);
  const auto& bias = program.blobs[d->bindings[2].index];
  REQUIRE(bias.size() == (16 * 16 * sizeof(float)) + (256 * 2));
  // Ligne 15 égale à la ligne 0, puis l'identité float16.
  CHECK(std::equal(bias.begin(), bias.begin() + 64, bias.begin() + (15 * 64)));
  std::uint16_t one = 0;
  std::uint16_t zero = 1;
  std::memcpy(&one, bias.data() + 1024 + (17 * 2), 2);
  std::memcpy(&zero, bias.data() + 1024 + 2, 2);
  CHECK(one == 0x3C00);
  CHECK(zero == 0);
}

// V5, tuiles 2D avec halo : proposées pour une Conv 3 × 3 de pas 1, B jamais partagée ; abaissées,
// une grille (colonnes de 16, lignes du groupe, images) et la mémoire partagée de deux fenêtres.
TEST_CASE("Réseau : tuiles à halo de la variante coopmat, proposées et abaissées",
          "[vk_backend][net][conv]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = build(chain_model(true, 16, 16));
  vk::net::Target target = rig.target;
  target.matrix_units = true;
  target.matrix_first = true;
  target.matrix_f16_acc = false;
  target.max_shared_memory = std::max<std::uint32_t>(target.max_shared_memory, 32768);
  if (target.subgroup_size == 0) target.subgroup_size = 32;
  std::size_t conv = 0;
  std::vector<vk::net::KernelChoice> options;
  for (std::size_t k = 0, seen = 0; k < graph.nodes.size(); ++k) {
    if (graph.nodes[k].op == kirari::lower::OpKind::Conv && ++seen == 2) {
      conv = k;
      options = require_value(vk::net::candidates(graph, k, target));
      break;
    }
  }
  const auto halo = std::ranges::find_if(options, [](const vk::net::KernelChoice& c) {
    return c.variant == "coopmat" && c.tuning.size() == 5 && c.tuning[4] == 1;
  });
  REQUIRE(halo != options.end());
  CHECK(halo->tuning[2] == 0U);
  CHECK(std::ranges::none_of(options, [](const vk::net::KernelChoice& c) {
    return c.variant.starts_with("coopmat") && c.tuning.size() == 5 && c.tuning[4] == 1 && c.tuning[2] == 1;
  }));
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  choices[conv] = *halo;
  const vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
  const auto d =
      std::ranges::find(program.dispatches, static_cast<std::uint32_t>(conv), &vk::net::Dispatch::node);
  REQUIRE(d != program.dispatches.end());
  REQUIRE(d->constants.size() == 41U);
  CHECK(d->constants[38] == 1U);  // HALO
  const std::uint32_t rows = halo->tuning[0] * halo->tuning[1];
  CHECK(d->groups[0] == 2U);  // 17 colonnes
  CHECK(d->groups[1] == (13 + rows - 1) / rows);
  // Une B partagée avec le halo est refusée.
  choices[conv].tuning[2] = 1;
  CHECK_FALSE(vk::net::lower(graph, choices, target).has_value());
  // Deux fenêtres de (lignes + 2) × 18 pixels, la tuile de l'épilogue et un uvec4 de B par tampon.
  CHECK(vk::net::detail::matrix_halo_pixels(8, 3, 3, 1, 1) == 10U * 18U);
  CHECK(vk::net::detail::matrix_halo_shared_bytes(4, 16, 180) == (2U * 180 * 2 * 16) + (4U * 256 * 4) + 32U);
  CHECK(vk::net::detail::matrix_halo_shared_bytes(4, 32, 180) == (2U * 180 * 5 * 16) + (4U * 256 * 4) + 32U);
  // Pas 2 : (2 × (lignes − 1) + 3) × 33 pixels, 33 colonnes pour 16 de sortie ; au pas 1, le compte d'avant.
  CHECK(vk::net::detail::matrix_halo_pixels(4, 3, 3, 1, 1, 2, 2) == 9U * 33U);
  CHECK(vk::net::detail::matrix_halo_pixels(8, 3, 3, 1, 1, 1, 1) == 10U * 18U);
  CHECK(vk::net::detail::matrix_halo_stride({.kh = 3, .kw = 3, .sh = 2, .sw = 2}));
  CHECK_FALSE(vk::net::detail::matrix_halo_stride({.kh = 3, .kw = 3, .sh = 3, .sw = 3}));
}

// Tuiles à halo de pas 2 (têtes des blocs de RIFE et de DistilDRBA) : proposées pour une 3 × 3 de pas 2 ;
// abaissées, la grille compte les colonnes et les lignes de sortie. Pas 3 : aucune.
TEST_CASE("Réseau : tuiles à halo de pas 2 de la variante coopmat, proposées et abaissées",
          "[vk_backend][net][conv]") {
  NetRig rig = make_net_rig();
  vk::net::Target target = rig.target;
  target.matrix_units = true;
  target.matrix_first = true;
  target.matrix_f16_acc = false;
  target.max_shared_memory = std::max<std::uint32_t>(target.max_shared_memory, 32768);
  if (target.subgroup_size == 0) target.subgroup_size = 32;
  // Une 1 × 1 d'abord : la 3 × 3 lit du Nhwc16, comme les têtes de bloc.
  const auto strided = [](std::int64_t stride) {
    ModelBuilder m;
    m.input("x", {1, 3, 27, 70}, kirari::lower::onnx::kFloat16);
    add_weight(m, "w0", {32, 3, 1, 1}, true, 40);
    add_weight(m, "w", {64, 32, 3, 3}, true, 41, 0.1F);
    m.node("Conv", {"x", "w0"}, {"c0"});
    m.node("Conv", {"c0", "w"}, {"y"},
           {attr_ints("pads", {1, 1, 1, 1}), attr_ints("strides", {stride, stride})});
    m.output("y", kirari::lower::onnx::kFloat16);
    return build(m);
  };
  const auto second_conv = [](const kirari::lower::Graph& g) {
    std::size_t seen = 0;
    for (std::size_t k = 0; k < g.nodes.size(); ++k)
      if (g.nodes[k].op == kirari::lower::OpKind::Conv && ++seen == 2) return k;
    FAIL("pas de seconde Conv");
    return std::size_t{0};
  };
  const auto is_halo = [](const vk::net::KernelChoice& c) {
    return c.variant.starts_with("coopmat") && c.tuning.size() > 4 && c.tuning[4] == 1;
  };
  const kirari::lower::Graph three = strided(3);
  const std::vector<vk::net::KernelChoice> three_options =
      require_value(vk::net::candidates(three, second_conv(three), target));
  CHECK(std::ranges::any_of(three_options,
                            [](const vk::net::KernelChoice& c) { return c.variant == "coopmat"; }));
  CHECK(std::ranges::none_of(three_options, is_halo));
  const kirari::lower::Graph graph = strided(2);
  const std::size_t conv = second_conv(graph);
  const std::vector<vk::net::KernelChoice> options = require_value(vk::net::candidates(graph, conv, target));
  const vk::net::KernelChoice halo{.variant = "coopmat", .tuning = {1, 4, 0, 0, 1, 2}};
  REQUIRE(std::ranges::contains(options, halo));
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  choices[conv] = halo;
  const vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
  const auto d =
      std::ranges::find(program.dispatches, static_cast<std::uint32_t>(conv), &vk::net::Dispatch::node);
  REQUIRE(d != program.dispatches.end());
  CHECK(d->constants[18] == 2U);  // SH
  CHECK(d->constants[19] == 2U);  // SW
  CHECK(d->constants[38] == 1U);  // HALO
  CHECK(d->groups[0] == 3U);      // 35 colonnes de sortie
  CHECK(d->groups[1] == 4U);      // 14 lignes de sortie, 4 par groupe
  CHECK(d->groups[2] == 2U);      // 4 tuiles de canaux, 2 par groupe
}

// V1, canaux découpés sur la grille : une Conv de 64 canaux (4 tuiles) est proposée à 2 tuiles
// par groupe, avec des tuiles de pixels plus hautes ; abaissée, la grille en z double.
TEST_CASE("Réseau : canaux découpés sur la grille de la variante coopmat", "[vk_backend][net][conv]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = build(chain_model(true, 16, 64));
  vk::net::Target target = rig.target;
  target.matrix_units = true;
  target.matrix_first = true;
  target.matrix_f16_acc = false;
  if (target.subgroup_size == 0) target.subgroup_size = 32;
  std::size_t conv = 0;
  std::vector<vk::net::KernelChoice> options;
  for (std::size_t k = 0, seen = 0; k < graph.nodes.size(); ++k) {
    if (graph.nodes[k].op == kirari::lower::OpKind::Conv && ++seen == 2) {
      conv = k;
      options = require_value(vk::net::candidates(graph, k, target));
      break;
    }
  }
  const auto split = std::ranges::find_if(options, [](const vk::net::KernelChoice& c) {
    return c.variant == "coopmat" && c.tuning.size() == 6 && c.tuning[5] == 2 && c.tuning[0] == 8;
  });
  REQUIRE(split != options.end());
  // Le choix déduit n'est jamais l'épilogue en registres (une petite grille met devant une découpe de K,
  // net/conv_matrix.h : matrix_fill_first).
  CHECK((options.front().tuning.size() < 4 || options.front().tuning[3] == 0));
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  choices[conv] = *split;
  const vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
  const auto d =
      std::ranges::find(program.dispatches, static_cast<std::uint32_t>(conv), &vk::net::Dispatch::node);
  REQUIRE(d != program.dispatches.end());
  REQUIRE(d->constants.size() == 41U);
  CHECK(d->constants[39] == 2U);  // NTG
  CHECK(d->groups[2] == 2U);
  // 3 tuiles par groupe ne divisent pas 4 ; 8 × 4 dépasse 16 fragments : refusés.
  choices[conv].tuning[5] = 3;
  CHECK_FALSE(vk::net::lower(graph, choices, target).has_value());
  choices[conv].tuning[5] = 4;
  CHECK_FALSE(vk::net::lower(graph, choices, target).has_value());
}

// V3 sur le GPU : la ConvTranspose 4 × 4 de pas 2 réécrite en une Conv 2 × 2 par phase,
// Concat et DepthToSpace (comme sur un appareil à matrices coopératives), contre l'interpréteur. Sous 16
// canaux, chaque phase laisserait sa tuile presque vide : une Conv 3 × 3 unique, DepthToSpace fondu. Le
// Concat des phases et le DepthToSpace passent en un dispatch (net_phase_space.comp), sur une rangée plus
// courte que sa tuile de 32 pixels et sur deux tuiles dont la seconde est entamée.
TEST_CASE("Réseau : ConvTranspose en une Conv sans zéros par phase", "[vk_backend][net][conv]") {
  NetRig rig = make_net_rig();
  // En float16, les phases en Nhwc16 lues par huit canaux (VEC) ; 24 canaux comme la dernière ConvTranspose
  // des blocs de RIFE, 48 avec la mémoire partagée de 64 canaux. Sortie de largeur multiple de 8 (STORE8) :
  // une tuile entamée (4 pixels), deux pleines, une pleine et une entamée.
  int store8 = 0;
  for (const bool half : {false, true}) {
    for (const auto& [cout, width] : {std::pair<std::int64_t, std::int64_t>{4, 6},
                                      {16, 6},
                                      {32, 6},
                                      {32, 45},
                                      {24, 37},
                                      {48, 7},
                                      {16, 4},
                                      {24, 64},
                                      {48, 36}}) {
      INFO("float16 " << half << ", cout " << cout << ", largeur " << width);
      ModelBuilder m;
      const std::int32_t type = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
      m.input("x", {1, 16, 5, width}, type);
      add_weight(m, "w", {16, cout, 4, 4}, half, 61);
      add_weight(m, "b", {cout}, half, 62);
      m.node("ConvTranspose", {"x", "w", "b"}, {"t"},
             {attr_ints("strides", {2, 2}), attr_ints("pads", {1, 1, 1, 1})});
      // Largeur multiple de 4 : la sortie du réseau elle-même, en plans (comme celle de DistilDRBA).
      if (width % 4 == 0)
        m.output("t", type);
      else
        m.node("Relu", {"t"}, {"y"}).output("y");
      kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
      require_ok(kirari::lower::infer_shapes(graph));
      const auto stats = require_value(
          kirari::lower::optimize(graph, {.transpose_conv_channels = 256, .transpose_phases = true}));
      CHECK(stats.transposes == 1);
      CHECK(std::ranges::count(graph.nodes, kirari::lower::OpKind::Conv, &kirari::lower::Node::op) ==
            (cout < 16 ? 1 : 4));
      const auto program = require_value(
          vk::net::lower(graph, require_value(vk::net::default_choices(graph, rig.target)), rig.target));
      const auto fused = std::ranges::find_if(program.dispatches, [](const vk::net::Dispatch& d) {
        return d.shader.starts_with("net_phase_space");
      });
      CHECK(std::ranges::count_if(program.dispatches, [](const vk::net::Dispatch& d) {
              return d.shader.starts_with("net_phase_space");
            }) == (cout < 16 ? 0 : 1));
      if (fused != program.dispatches.end()) {
        REQUIRE(fused->constants.size() == 8);
        CHECK(fused->constants[5] == (cout <= 32 ? 32U : 64U));
        CHECK(fused->constants[6] == (half ? 1U : 0U));
        if (!half || width % 4 != 0) CHECK(fused->constants[7] == 0U);
        store8 += static_cast<int>(fused->constants[7]);
      }
      const std::vector<kirari::lower::NamedValue> inputs{
          {"x", test_values(half ? kirari::lower::DataType::F16 : kirari::lower::DataType::F32,
                            {1, 16, 5, width}, 63)}};
      check_all_variants(rig, graph, inputs, half ? kFp16 : kFp32);
    }
  }
  CHECK(store8 > 0);
}
