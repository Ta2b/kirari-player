// Les passes du moteur Vulkan (engine_passes) gardent les sorties du réseau : l'interpréteur sur le graphe
// importé contre l'interpréteur sur le graphe que le moteur abaisse, sur RIFE et SPAN en petit (A44-11).
// L'entrée est une image lisse décalée d'une image à l'autre : sur du bruit, un réseau à flot optique
// amplifie le moindre arrondi et la concordance ne mesure plus les passes.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/test_util.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "kernels/ref/half.h"
#include "lower/graph.h"
#include "lower/onnx_model.h"
#include "lower/passes.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

// Dégradés sinusoïdaux dans [0,1 ; 0,9], un par canal, décalés de deux pixels toutes les trois couches.
kirari::lower::Value smooth_input(const kirari::lower::Tensor& tensor) {
  kirari::lower::Value value = kirari::lower::make_value(tensor.type, tensor.dims);
  const auto width = static_cast<std::size_t>(tensor.dims[3]);
  const std::size_t plane = width * static_cast<std::size_t>(tensor.dims[2]);
  for (std::size_t k = 0; k < value.f.size(); ++k) {
    const std::size_t c = k / plane;
    const auto x = static_cast<float>((k % width) + (c >= 3 ? 2U : 0U));
    const auto y = static_cast<float>((k % plane) / width);
    const float v = 0.5F + (0.4F * std::sin((0.21F * x) + (0.17F * y) + static_cast<float>(c % 3)));
    value.f[k] = tensor.type == kirari::lower::DataType::F16 ? kernels::ref::round_to_half(v) : v;
  }
  return value;
}

double psnr_db(const std::vector<float>& got, const std::vector<float>& want) {
  double error = 0.0;
  for (std::size_t k = 0; k < want.size(); ++k) {
    const double d = static_cast<double>(got[k]) - static_cast<double>(want[k]);
    error += d * d;
  }
  if (error == 0.0) return 200.0;
  return 10.0 * std::log10(static_cast<double>(want.size()) / error);
}

// La concordance, en dB, entre le graphe importé et celui que le moteur abaisse pour cette cible.
double passes_fidelity(const kirari::lower::test::ModelBuilder& model, bool half, bool matrices) {
  const kirari::lower::Graph before = kirari::lower::test::build(model);
  kirari::lower::Graph after = before;
  const vk::net::Target target{.f16_storage = true, .matrix_units = matrices};
  require_ok(vk::net::engine_passes(after, "essai", half, target));
  require_ok(kirari::lower::validate(after));
  std::vector<kirari::lower::NamedValue> inputs;
  for (const kirari::lower::TensorId id : before.inputs)
    inputs.push_back({.name = before.tensors[id].name, .value = smooth_input(before.tensors[id])});
  const std::vector<kirari::lower::Value> want = run_reference(before, inputs);
  const std::vector<kirari::lower::Value> got = run_reference(after, inputs);
  REQUIRE(got.size() == want.size());
  REQUIRE(got[0].dims == want[0].dims);
  return psnr_db(got[0].f, want[0].f);
}

// Le bloc résiduel de RIFE : Conv, Mul par une constante par canal, Add de l'entrée, LeakyRelu, deux fois.
// Le Mul se fond dans les poids de la Conv (fuse_conv_bias), arrondis en float16 dans un modèle float16.
kirari::lower::test::ModelBuilder scaled_blocks(bool half, int channels = 8) {
  kirari::lower::test::ModelBuilder m(17);
  const std::int32_t type = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  m.input("x", {1, channels, 12, 16}, type);
  std::string from = "x";
  for (std::size_t block = 0; block < 2; ++block) {
    const std::string tag = std::to_string(block);
    add_weight(m, "w" + tag, {channels, channels, 3, 3}, half, 81 + (3 * block), 0.15F);
    add_weight(m, "b" + tag, {channels}, half, 82 + (3 * block), 0.1F);
    add_weight(m, "beta" + tag, {1, channels, 1, 1}, half, 83 + (3 * block), 0.4F);
    m.node("Conv", {from, "w" + tag, "b" + tag}, {"c" + tag},
           {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})});
    m.node("Mul", {"c" + tag, "beta" + tag}, {"s" + tag});
    m.node("Add", {"s" + tag, from}, {"r" + tag});
    m.node("LeakyRelu", {"r" + tag}, {block == 1 ? "y" : "l" + tag},
           {kirari::lower::test::attr_float("alpha", 0.2F)});
    from = "l" + tag;
  }
  m.output("y", type);
  return m;
}

// La première Conv d'un bloc de DistilDRBA en petit : x [1, 24, 12, 16] → Conv 3 × 3 de pas 2 vers
// 16 canaux, Relu.
kirari::lower::test::ModelBuilder input_conv(bool half) {
  kirari::lower::test::ModelBuilder m(17);
  const std::int32_t type = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  m.input("x", {1, 24, 12, 16}, type);
  add_weight(m, "w", {16, 24, 3, 3}, half, 91, 0.2F);
  add_weight(m, "b", {16}, half, 92, 0.1F);
  m.node("Conv", {"x", "w", "b"}, {"c"},
         {kirari::lower::test::attr_ints("strides", {2, 2}),
          kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})});
  m.node("Relu", {"c"}, {"y"});
  m.output("y", type);
  return m;
}

}  // namespace

TEST_CASE("Réseau : les passes du moteur gardent la sortie de RIFE et de SPAN en float",
          "[vk_backend][net][passes]") {
  for (const bool matrices : {false, true}) {
    CAPTURE(matrices);
    // En float, seules les réécritures jouent : l'écart est celui de l'ordre des sommes.
    CHECK(passes_fidelity(rife_like(false), false, matrices) > 100.0);
    CHECK(passes_fidelity(span_like(false), false, matrices) > 100.0);
    CHECK(passes_fidelity(scaled_blocks(false), false, matrices) > 100.0);
  }
}

TEST_CASE("Réseau : les passes du moteur gardent la sortie de RIFE et de SPAN en float16",
          "[vk_backend][net][passes]") {
  for (const bool matrices : {false, true}) {
    CAPTURE(matrices);
    // En float16, les poids fondus ou réécrits sont arrondis une fois (pass_fuse.cpp) : au-dessus du pas
    // d'une image 8 bits (59 dB), loin d'un défaut de passe (moins de 30 dB).
    CHECK(passes_fidelity(rife_like(true), true, matrices) > 60.0);
    CHECK(passes_fidelity(span_like(true), true, matrices) > 60.0);
    const double scaled = passes_fidelity(scaled_blocks(true), true, matrices);
    CHECK(scaled > 60.0);
    CHECK(scaled < 200.0);  // les poids fondus sont bien arrondis : la passe a joué
  }
}

TEST_CASE("Réseau : les passes du moteur réécrivent la ConvTranspose, avec ou sans matrices coopératives",
          "[vk_backend][net][passes]") {
  kirari::lower::Graph graph = kirari::lower::test::build(rife_like(false));
  require_ok(vk::net::engine_passes(graph, "essai", false, {.f16_storage = true, .matrix_units = true}));
  CHECK(kirari::lower::test::count_ops(graph, kirari::lower::OpKind::ConvTranspose) == 0);
  // Sans matrices : une seule Conv, jamais de phases (elles coûtent un Concat et un DepthToSpace).
  kirari::lower::Graph plain = kirari::lower::test::build(rife_like(false));
  const std::size_t convs = kirari::lower::test::count_ops(plain, kirari::lower::OpKind::Conv);
  const std::size_t concats = kirari::lower::test::count_ops(plain, kirari::lower::OpKind::Concat);
  require_ok(vk::net::engine_passes(plain, "essai", false, {.f16_storage = true, .matrix_units = false}));
  CHECK(kirari::lower::test::count_ops(plain, kirari::lower::OpKind::ConvTranspose) == 0);
  CHECK(kirari::lower::test::count_ops(plain, kirari::lower::OpKind::Conv) == convs + 1);
  CHECK(kirari::lower::test::count_ops(plain, kirari::lower::OpKind::Concat) <= concats);
}

TEST_CASE(
    "RIFE Vulkan : les poids et le calcul passent en float avant les passes, interfaces FP16 inchangées",
    "[vk_backend][net][passes]") {
  const auto model = scaled_blocks(true, 11);
  const auto before = kirari::lower::test::build(model);
  auto stable = before;
  const vk::net::Target target{.f16_storage = true, .matrix_units = true};
  require_ok(vk::net::engine_passes(stable, "rife_v4.25", true, target));
  REQUIRE(stable.inputs.size() == 1);
  REQUIRE(stable.outputs.size() == 1);
  const auto in = stable.inputs.front();
  const auto out = stable.outputs.front();
  CHECK(stable.tensors[in].name == before.tensors[before.inputs.front()].name);
  CHECK(stable.tensors[out].name == before.tensors[before.outputs.front()].name);
  CHECK(stable.tensors[in].type == kirari::lower::DataType::F16);
  CHECK(stable.tensors[out].type == kirari::lower::DataType::F16);
  for (std::size_t k = 0; k < stable.tensors.size(); ++k) {
    if (k != in && k != out) CHECK(stable.tensors[k].type != kirari::lower::DataType::F16);
  }
  // Le même réseau d'une autre famille ne change pas de politique.
  auto other = before;
  require_ok(vk::net::engine_passes(other, "autre", true, target));
  CHECK(std::ranges::any_of(other.tensors, [](const kirari::lower::Tensor& t) {
    return t.kind == kirari::lower::TensorKind::Constant && t.type == kirari::lower::DataType::F16;
  }));
}

// L'entrée copiée en Nhwc16 (OptimizeOptions::input_nhwc, forcée ici : lavapipe n'a pas de matrices
// coopératives) : chaque variante de la Conv qui lit la copie contre l'interpréteur, et la sortie contre
// celle du graphe sans la copie.
TEST_CASE("Réseau : une entrée lue par une Conv seule passe en Nhwc16", "[vk_backend][net][passes]") {
  NetRig rig = make_net_rig();
  for (const bool half : {false, true}) {
    CAPTURE(half);
    if (half) require_f16(rig);
    const auto type = half ? kirari::lower::DataType::F16 : kirari::lower::DataType::F32;
    const Tolerance tolerance = half ? kFp16 : kFp32;
    const std::vector<kirari::lower::NamedValue> inputs{{"x", test_values(type, {1, 24, 12, 16}, 93)}};
    kirari::lower::Graph plain = kirari::lower::test::build(input_conv(half));
    (void)require_value(kirari::lower::optimize(plain));
    kirari::lower::Graph copied = kirari::lower::test::build(input_conv(half));
    const auto stats = require_value(kirari::lower::optimize(copied, {.input_nhwc = true}));
    CHECK(stats.input_copies == 1);
    REQUIRE(copied.nodes.size() == 2);
    REQUIRE(copied.nodes[0].op == kirari::lower::OpKind::Identity);
    const kirari::lower::TensorId x = copied.nodes[1].inputs[kirari::lower::kConvX];
    CHECK(copied.tensors[x].layout == kirari::lower::Layout::Nhwc16);
    const std::vector<kirari::lower::Value> want = run_on_device(rig, plain, inputs);
    const std::vector<vk::net::KernelChoice> defaults =
        require_value(vk::net::default_choices(copied, rig.target));
    const auto options = require_value(vk::net::candidates(copied, 1, rig.target));
    for (const vk::net::KernelChoice& option : options) {
      INFO("variante " << option.variant);
      std::vector<vk::net::KernelChoice> choices = defaults;
      choices[1] = option;
      check_graph(rig, copied, inputs, tolerance, choices);
      const std::vector<kirari::lower::Value> got = run_on_device(rig, copied, inputs, choices);
      REQUIRE(got.size() == 1);
      require_close(got[0], want[0], tolerance, "sans la copie");
    }
  }
}
