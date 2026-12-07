// Le transformeur de GMFlow (graphe « paire » de GMFSS, tools/gmfss/export_gmfss.py) sur le moteur Vulkan :
// chacune de ses opérations contre l'interpréteur en float, puis la paire entière, qui s'abaisse sans refus
// et, test caché, tourne sur l'appareil contre l'interpréteur. Sans le modèle (KIRARI_GMFSS_MODEL_DIR), ces
// deux derniers sont sautés.
//   kirari_vk_backend_tests "[.gmfss_pair]"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <map>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/ops.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_float;
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;
using kirari::lower::test::tensor_f32;
using kirari::lower::test::tensor_i64;

namespace {

namespace fs = std::filesystem;

using Dims = std::vector<std::int64_t>;

// Le modèle optimisé, ses entrées de valeurs déterministes dans [lo, hi[, contre l'interpréteur.
void check_model(const ModelBuilder& m, const std::vector<std::pair<std::string, Dims>>& inputs,
                 float lo = -1.0F, float hi = 1.0F, Tolerance tolerance = kFp32) {
  NetRig rig = make_net_rig();
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  std::vector<kirari::lower::NamedValue> values;
  std::size_t seed = 21;
  for (const auto& [name, dims] : inputs)
    values.push_back({name, test_values(kirari::lower::DataType::F32, dims, seed++, lo, hi)});
  check_graph(rig, graph, values, tolerance);
}

// La paire à 256 × 192 (le banc du deuxième lot), passes du moteur jouées. En float16, les Cast entre
// flottants restent pour l'interpréteur, qui exige des types égaux ; en float, tout est float et ils
// disparaissent.
kirari::lower::Graph pair_graph(const NetRig& rig, bool fp16) {
  const fs::path model = fs::path(KIRARI_GMFSS_MODEL_DIR) / "gmfss_fortuna_union_pair.onnx";
  if (!fs::exists(model)) SKIP("pas de paire GMFSS : " << model.string());
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx_file(model));
  const std::vector<kirari::lower::InputShape> shapes{{.name = "frames", .dims = {1, 6, 192, 256}}};
  require_ok(kirari::lower::infer_shapes(graph, shapes));
  require_ok(vk::net::engine_passes(graph, "gmfss_pair", fp16, rig.target, !fp16));
  // Les Cast d'un booléen vers float16 (les comparaisons de metricnet) gardent leur cible : en float,
  // l'interpréteur, qui relit les types des attributs, doit y lire float aussi.
  for (kirari::lower::Node& node : graph.nodes) {
    auto* cast = std::get_if<kirari::lower::CastAttrs>(&node.attrs);
    if (!fp16 && cast != nullptr && cast->to == kirari::lower::DataType::F16)
      cast->to = kirari::lower::DataType::F32;
  }
  return graph;
}

}  // namespace

TEST_CASE("GMFSS : MatMul aux lots diffusés", "[vk_backend][net][gmfss]") {
  {
    ModelBuilder m;
    m.input("x", {2, 3, 5, 7}).weight("w", {3, 7, 4}, weights(84, 31));
    m.node("MatMul", {"x", "w"}, {"y"}).output("y");
    check_model(m, {{"x", {2, 3, 5, 7}}});
  }
  {
    ModelBuilder m;
    m.input("x", {2, 1, 5, 6}).input("z", {1, 3, 6, 4});
    m.node("MatMul", {"x", "z"}, {"y"}).output("y");
    check_model(m, {{"x", {2, 1, 5, 6}}, {"z", {1, 3, 6, 4}}});
  }
  {
    // L'attention de GMFlow : (lot, jetons, canaux) × (lot, canaux, jetons).
    ModelBuilder m;
    m.input("q", {2, 48, 32}).input("k", {2, 32, 48});
    m.node("MatMul", {"q", "k"}, {"y"}).output("y");
    check_model(m, {{"q", {2, 48, 32}}, {"k", {2, 32, 48}}});
  }
}

TEST_CASE("GMFSS : Softmax, LayerNormalization, InstanceNormalization", "[vk_backend][net][gmfss]") {
  // Des lignes plus longues que le groupe (300 > 256), puis un axe intérieur.
  for (const std::int64_t axis : {-1, 1}) {
    ModelBuilder m;
    m.input("x", {2, 3, 4, 300}).node("Softmax", {"x"}, {"y"}, {attr_int("axis", axis)}).output("y");
    check_model(m, {{"x", {2, 3, 4, 300}}}, -4.0F, 4.0F);
    // Au-delà de 88, exp déborde en float : seul le décalage par le maximum tient (S3-09).
    check_model(m, {{"x", {2, 3, 4, 300}}}, -100.0F, 100.0F);
  }
  {
    ModelBuilder m;
    m.input("x", {1, 50, 128}).weight("s", {128}, weights(128, 32)).weight("b", {128}, weights(128, 33));
    m.node("LayerNormalization", {"x", "s", "b"}, {"y"},
           {attr_int("axis", -1), attr_float("epsilon", 1e-5F)});
    m.output("y");
    check_model(m, {{"x", {1, 50, 128}}}, -2.0F, 3.0F);
    // Une moyenne loin de zéro : E[x²] − E[x]² y perdrait la variance, deux passes la gardent (S3-09).
    // L'entrée float à 1000 près ne vaut qu'à 6e-5 près, soit 7e-5 après division par l'écart type (0,87) :
    // la marge absolue en tient compte, une variance en une passe s'en écarte de 1e-2 et plus.
    check_model(m, {{"x", {1, 50, 128}}}, 1000.0F, 1003.0F, {.rtol = 1e-4F, .atol = 2e-4F});
  }
  {
    // Deux axes normalisés ensemble, sans biais.
    ModelBuilder m;
    m.input("x", {2, 3, 6, 7}).weight("s", {6, 7}, weights(42, 34));
    m.node("LayerNormalization", {"x", "s"}, {"y"}, {attr_int("axis", 2)}).output("y");
    check_model(m, {{"x", {2, 3, 6, 7}}});
  }
  for (const Dims& dims : {Dims{2, 4, 9, 31}, Dims{2, 4, 300}}) {
    ModelBuilder m;
    m.input("x", dims).weight("s", {4}, weights(4, 35)).weight("b", {4}, weights(4, 36));
    m.node("InstanceNormalization", {"x", "s", "b"}, {"y"}, {attr_float("epsilon", 1e-5F)}).output("y");
    check_model(m, {{"x", dims}}, -1.0F, 2.0F);
  }
}

TEST_CASE("GMFSS : Erf", "[vk_backend][net][gmfss]") {
  ModelBuilder m;
  m.input("x", {1, 3, 9, 40}).node("Erf", {"x"}, {"y"}).output("y");
  check_model(m, {{"x", {1, 3, 9, 40}}}, -3.0F, 3.0F);
}

// Les fenêtres de GMFlow au-delà du rang 4 (net_strided.comp) : partition par Reshape et Transpose de rang 6,
// dépliage des voisinages 3 × 3 par deux Gather d'indices affines, produit diffusé et somme de rang 7,
// Softmax sur un axe intérieur de rang 7.
TEST_CASE("GMFSS : rangs 5 à 7 et Gather d'indices affines", "[vk_backend][net][gmfss]") {
  {
    ModelBuilder m;
    m.input("x", {1, 8, 6, 8}).ints("six", {1, 8, 2, 3, 2, 4}).ints("four", {4, 8, 3, 4});
    m.node("Reshape", {"x", "six"}, {"r"});
    m.node("Transpose", {"r"}, {"t"}, {attr_ints("perm", {0, 2, 4, 1, 3, 5})});
    m.node("Reshape", {"t", "four"}, {"y"}).output("y");
    check_model(m, {{"x", {1, 8, 6, 8}}});
  }
  {
    // Indices [k][y] = k + y : la ligne y de la fenêtre k, sur une image bordée de 1.
    ModelBuilder m;
    m.input("x", {2, 3, 7, 9});
    std::vector<std::int64_t> rows;
    std::vector<std::int64_t> cols;
    for (std::int64_t k = 0; k < 3; ++k) {
      for (std::int64_t y = 0; y < 5; ++y) rows.push_back(k + y);
      for (std::int64_t x = 0; x < 7; ++x) cols.push_back(k + x);
    }
    m.initializer(tensor_i64("rows", {3, 5}, rows)).initializer(tensor_i64("cols", {3, 7}, cols));
    m.node("Gather", {"x", "rows"}, {"g"}, {attr_int("axis", 2)});  // 2 × 3 × 3 × 5 × 9
    m.node("Gather", {"g", "cols"}, {"y"}, {attr_int("axis", 4)});  // 2 × 3 × 3 × 5 × 3 × 7
    m.output("y");
    check_model(m, {{"x", {2, 3, 7, 9}}});
  }
  {
    ModelBuilder m;
    m.input("x", {2, 1, 9, 2, 2, 3, 4}).input("z", {2, 2, 9, 1, 1, 3, 4}).ints("axes", {2});
    m.node("Softmax", {"x"}, {"s"}, {attr_int("axis", 2)});
    m.node("Mul", {"s", "z"}, {"p"});
    m.node("ReduceSum", {"p", "axes"}, {"y"}, {attr_int("keepdims", 0)}).output("y");
    check_model(m, {{"x", {2, 1, 9, 2, 2, 3, 4}}, {"z", {2, 2, 9, 1, 1, 3, 4}}}, -3.0F, 3.0F);
  }
}

// Le seuil de metricnet (Greater puis Cast vers un flottant) et le masque constant de l'attention (Where).
TEST_CASE("GMFSS : comparaison suivie d'un Cast, Where d'une condition constante",
          "[vk_backend][net][gmfss]") {
  {
    ModelBuilder m;
    m.input("x", {1, 6, 10}).input("z", {1, 1, 10});
    m.node("Greater", {"x", "z"}, {"g"});
    m.node("Cast", {"g"}, {"y"}, {attr_int("to", kirari::lower::onnx::kFloat)}).output("y");
    check_model(m, {{"x", {1, 6, 10}}, {"z", {1, 1, 10}}});
  }
  for (const bool scalar_first : {true, false}) {
    ModelBuilder m;
    m.input("x", {2, 5, 9});
    std::vector<std::int64_t> cond(45);
    for (std::size_t k = 0; k < cond.size(); ++k) cond[k] = (k % 3 == 0) ? 1 : 0;
    m.initializer(tensor_i64("cond", {5, 9}, cond));
    m.initializer(tensor_f32("fill", {}, std::vector<float>{-100.0F}));
    if (scalar_first) {
      m.node("Where", {"cond", "fill", "x"}, {"y"});
    } else {
      m.node("Where", {"cond", "x", "fill"}, {"y"});
    }
    m.output("y");
    check_model(m, {{"x", {2, 5, 9}}});
  }
}

// Les masques calculés de l'attention en 1080p : booléens rangés en 0 et 1, lus par Not, And, Where et Tile.
TEST_CASE("GMFSS : booléens calculés lus par Not, And, Where et Tile", "[vk_backend][net][gmfss]") {
  namespace onnx = kirari::lower::onnx;
  {
    // Le masque des fenêtres décalées : Equal, Not, Cast vers le booléen, Where d'un scalaire.
    ModelBuilder m;
    m.input("x", {2, 6, 10}).input("z", {1, 6, 1});
    m.initializer(tensor_f32("fill", {}, std::vector<float>{-100.0F}));
    m.node("Greater", {"x", "z"}, {"g"});
    m.node("Not", {"g"}, {"n"});
    m.node("Cast", {"n"}, {"c"}, {attr_int("to", onnx::kBool)});
    m.node("Where", {"c", "fill", "x"}, {"y"}).output("y");
    check_model(m, {{"x", {2, 6, 10}}, {"z", {1, 6, 1}}});
  }
  {
    // Les bords de la corrélation locale : deux bornes réunies par And, puis Not et Cast vers un flottant.
    ModelBuilder m;
    m.input("x", {2, 7, 9}).input("lo", {1, 1, 9}).input("hi", {2, 7, 1});
    m.node("GreaterOrEqual", {"x", "lo"}, {"a"});
    m.node("Less", {"x", "hi"}, {"b"});
    m.node("And", {"a", "b"}, {"ab"});
    m.node("Not", {"ab"}, {"n"});
    m.node("Cast", {"n"}, {"y"}, {attr_int("to", onnx::kFloat)}).output("y");
    check_model(m, {{"x", {2, 7, 9}}, {"lo", {1, 1, 9}}, {"hi", {2, 7, 1}}});
  }
  {
    // Le masque répété pour chaque tête : Tile d'un flottant, puis d'un booléen avant son Cast.
    ModelBuilder m;
    m.input("x", {3, 4, 5}).input("z", {3, 1, 5}).ints("reps", {2, 1, 3});
    m.node("Tile", {"x", "reps"}, {"t"}).output("t");
    m.node("Equal", {"x", "z"}, {"e"});
    m.node("Tile", {"e", "reps"}, {"te"});
    m.node("Cast", {"te"}, {"y"}, {attr_int("to", onnx::kFloat)}).output("y");
    check_model(m, {{"x", {3, 4, 5}}, {"z", {3, 1, 5}}});
  }
}

TEST_CASE("GMFSS : la paire s'abaisse sans refus", "[vk_backend][net][gmfss]") {
  NetRig rig = make_net_rig();
  // En float, puis en float16 (les Cast entre flottants restent).
  const bool fp16 = GENERATE(false, true);
  const kirari::lower::Graph graph = pair_graph(rig, fp16);
  // Chaque refus, un par opérateur : la liste de ce qui manque encore.
  std::map<std::string, std::string> refused;
  vk::net::Lowerer lowerer(graph, rig.target);
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const std::string op(kirari::lower::name(graph.nodes[k].op));
    auto options = vk::net::candidates(graph, k, rig.target);
    if (!options) {
      refused.emplace(op, describe(options.error()));
      continue;
    }
    if (auto ok = lowerer.node(k, options->front()); !ok) refused.emplace(op, describe(ok.error()));
  }
  for (const auto& [op, why] : refused) UNSCOPED_INFO(op << " : " << why);
  CHECK(refused.empty());
}

// Les encodages de position de GMFlow : Sin et Cos, l'argument hors de [-π, π] compris.
TEST_CASE("GMFSS : Sin et Cos des encodages de position", "[vk_backend][net][gmfss]") {
  ModelBuilder m;
  m.input("x", {2, 8, 12});
  m.initializer(tensor_f32("k", {}, std::vector<float>{20.0F}));
  m.node("Mul", {"x", "k"}, {"a"});
  m.node("Sin", {"a"}, {"s"}).output("s");
  m.node("Cos", {"a"}, {"c"}).output("c");
  check_model(m, {{"x", {2, 8, 12}}});
}

// Les deux graphes de production à la taille jouée (1080p : paire en 1088 × 1920, fusion à la demi-taille) :
// les masques de l'attention de GMFlow (fenêtres décalées, bords de la corrélation), pliés à 256 × 192,
// dépassent la borne du pliage en 1080p et doivent s'abaisser en booléens rangés en 0 et 1.
TEST_CASE("GMFSS : paire et fusion s'abaissent sans refus en 1080p", "[vk_backend][net][gmfss]") {
  NetRig rig = make_net_rig();
  const bool fusion = GENERATE(false, true);
  const fs::path model = fs::path(KIRARI_GMFSS_MODEL_DIR) /
                         (fusion ? "gmfss_fortuna_union_fusion.onnx" : "gmfss_fortuna_union_pair.onnx");
  if (!fs::exists(model)) SKIP("pas de graphe GMFSS : " << model.string());
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx_file(model));
  std::vector<kirari::lower::InputShape> shapes;
  if (fusion) {
    constexpr std::int64_t kH = 544;
    constexpr std::int64_t kW = 960;
    shapes = {{.name = "half0", .dims = {1, 3, kH, kW}},
              {.name = "half1", .dims = {1, 3, kH, kW}},
              {.name = "time", .dims = {1, 1, 1, 1}}};
    for (const std::string side : {"0", "1"}) {
      shapes.push_back({.name = "warped" + side + "_1", .dims = {1, 67, kH, kW}});
      shapes.push_back({.name = "warped" + side + "_2", .dims = {1, 128, kH / 2, kW / 2}});
      shapes.push_back({.name = "warped" + side + "_3", .dims = {1, 192, kH / 4, kW / 4}});
    }
  } else {
    shapes = {{.name = "frames", .dims = {1, 6, 1088, 1920}}};
  }
  require_ok(kirari::lower::infer_shapes(graph, shapes));
  require_ok(vk::net::engine_passes(graph, fusion ? "gmfss_fusion" : "gmfss_pair", true, rig.target));
  std::map<std::string, std::string> refused;
  vk::net::Lowerer lowerer(graph, rig.target);
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const std::string op(kirari::lower::name(graph.nodes[k].op));
    auto options = vk::net::candidates(graph, k, rig.target);
    if (!options) {
      refused.emplace(op, describe(options.error()));
      continue;
    }
    if (auto ok = lowerer.node(k, options->front()); !ok) refused.emplace(op, describe(ok.error()));
  }
  for (const auto& [op, why] : refused) UNSCOPED_INFO(op << " : " << why);
  CHECK(refused.empty());
}

TEST_CASE("GMFSS : la paire sur l'appareil contre l'interpréteur", "[vk_backend][net][.gmfss_pair]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = pair_graph(rig, false);
  // Deux images lisses, la seconde décalée de 3 pixels vers la droite : un mouvement que GMFlow suit.
  kirari::lower::Value frames{.type = kirari::lower::DataType::F32, .dims = {1, 6, 192, 256}};
  frames.f.resize(std::size_t{6} * 192 * 256);
  for (std::size_t c = 0; c < 6; ++c) {
    const float shift = c < 3 ? 0.0F : 3.0F;
    for (std::size_t y = 0; y < 192; ++y) {
      for (std::size_t x = 0; x < 256; ++x) {
        const float u = static_cast<float>(x) - shift;
        const float v = static_cast<float>(y);
        const float block = u > 90.0F && u < 150.0F && v > 60.0F && v < 120.0F ? 0.15F : 0.0F;
        frames.f[(((c * 192) + y) * 256) + x] =
            0.5F + (0.3F * std::sin((0.05F * u) + static_cast<float>(c % 3)) * std::cos(0.07F * v)) + block;
      }
    }
  }
  const std::vector<kirari::lower::NamedValue> inputs{{"frames", frames}};
  const std::vector<kirari::lower::Value> got =
      run_on_device(rig, graph, inputs, {}, std::chrono::minutes(10));
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  REQUIRE(got.size() == want.size());
  for (std::size_t k = 0; k < got.size(); ++k) {
    const std::string& name = graph.tensors[graph.outputs[k]].name;
    double sum = 0.0;
    float worst = 0.0F;
    for (std::size_t i = 0; i < got[k].f.size(); ++i) {
      const float e = std::fabs(got[k].f[i] - want[k].f[i]);
      sum += e;
      worst = std::max(worst, e);
    }
    WARN(std::format("{} : écart moyen {:.3g}, max {:.3g}", name, sum / static_cast<double>(got[k].f.size()),
                     worst));
    require_close(got[k], want[k], {.rtol = 1e-3F, .atol = 1e-3F}, name);
  }
}
