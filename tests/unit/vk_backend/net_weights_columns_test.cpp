// Les poids des matrices rangés en colonnes (essai --vk-weights-columns, Target::weights_columns) : aux
// indices que lisent net_conv_coopmat.glsl et net_conv_cn_wino_f16.comp avec B_COLS, chaque tuile de B a les
// mêmes valeurs qu'au rangement en lignes, donc les mêmes produits ; l'abaissement ne change rien sans
// l'essai ; les réglages cN_wino qui déversent leurs registres sur RDNA 3 n'y sont plus proposés. Sur un
// appareil à matrices coopératives, chaque variante avec et sans l'essai, sorties identiques au bit près ;
// ailleurs (lavapipe), rien ne s'exécute. Les instructions gagnées (ACO, appareils RADV nuls gfx1152 et
// gfx1201) sont dans docs/moteurs.md.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/conv_cn_wino.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

kirari::lower::Graph build(const ModelBuilder& model) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(model.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// Une 3 × 3 de 16 → c, une 3 × 3 de c → c (cN_wino et coopmat), puis la fin de bloc de SPAN (une 3 × 3 suivie
// d'une 1 × 1 à porte, fondue dans cN_wino), une 1 × 1 de c → 8 (coopmat seule) : tout ce qui lit des poids
// en matrice.
ModelBuilder matrix_model(std::int64_t c, std::int64_t h = 13, std::int64_t w = 37) {
  ModelBuilder m;
  m.input("x", {1, 16, h, w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {c, 16, 3, 3}, true, 71);
  add_weight(m, "b1", {c}, true, 72);
  add_weight(m, "w2", {c, c, 3, 3}, true, 73, 0.1F);
  add_weight(m, "b2", {c}, true, 74);
  add_weight(m, "w3", {c, c, 3, 3}, true, 75, 0.1F);
  add_weight(m, "b3", {c}, true, 76);
  add_weight(m, "w4", {c, c, 1, 1}, true, 77, 0.2F);
  add_weight(m, "b4", {c}, true, 78);
  add_weight(m, "w5", {8, c, 1, 1}, true, 79);
  add_weight(m, "b5", {8}, true, 80);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Relu", {"c2"}, {"r2"});
  m.node("Conv", {"r2", "w3", "b3"}, {"c3"}, {same});
  m.node("Conv", {"c3", "w4", "b4"}, {"c4"}).node("Sigmoid", {"c4"}, {"a"});
  m.node("Add", {"c3", "r2"}, {"s"}).node("Mul", {"s", "a"}, {"g"});
  m.node("Conv", {"g", "w5", "b5"}, {"y"});
  m.output("y", kirari::lower::onnx::kFloat16);
  return m;
}

// Une RDNA 3 sans GPU : tuiles 16 × 16 × 16 à sommes float et float16, sous-groupes de 32 ou 64.
vk::net::Target rdna3_target(bool columns) {
  return {.f16_storage = true,
          .f16_math = true,
          .matrix_units = true,
          .matrix_first = true,
          .matrix_f16_acc = true,
          .weights_columns = columns,
          .matrix_f16_sums_wide = true,
          .subgroup_size = 64,
          .subgroup_min = 32,
          .subgroup_max = 64,
          .max_shared_memory = 65536,
          .max_workgroup_invocations = 1024};
}

kirari::lower::Tensor random_weights(std::int64_t cout, std::int64_t cin, std::int64_t k, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
  kirari::lower::Tensor w;
  w.kind = kirari::lower::TensorKind::Constant;
  w.dims = {cout, cin, k, k};
  w.known = true;
  w.value.f.resize(static_cast<std::size_t>(cout * cin * k * k));
  for (float& v : w.value.f) v = uniform(rng);
  return w;
}

std::uint16_t half_at(const std::vector<std::byte>& blob, std::size_t index) {
  std::uint16_t bits = 0;
  std::memcpy(&bits, blob.data() + (index * 2), 2);
  return bits;
}

// Les deux tuiles 16 × 16 lues du noyau : (r, c) en lignes au pas rows_stride dès rows_at, en colonnes au pas
// 16 dès cols_at.
bool same_tile(const std::vector<std::byte>& rows, std::size_t rows_at, std::size_t rows_stride,
               const std::vector<std::byte>& cols, std::size_t cols_at) {
  bool same = true;
  for (std::size_t r = 0; r < 16; ++r) {
    for (std::size_t c = 0; c < 16; ++c)
      same = same && half_at(rows, rows_at + (r * rows_stride) + c) == half_at(cols, cols_at + (c * 16) + r);
  }
  return same;
}

std::vector<const vk::net::Dispatch*> dispatches_of(const vk::net::Program& program, std::size_t node) {
  std::vector<const vk::net::Dispatch*> out;
  for (const vk::net::Dispatch& d : program.dispatches)
    if (d.node == node) out.push_back(&d);
  return out;
}

bool is_matrix(const vk::net::KernelChoice& c) {
  return c.variant == "coopmat" || c.variant == "coopmat_acc16" ||
         vk::net::detail::cn_wino_channels(c.variant);
}

}  // namespace

// net_conv_coopmat.glsl avec B_COLS lit la tuile (k, j) à b_at = k × NP + j × 256 au pas 16, en colonnes ; en
// mémoire partagée (SHARED_B), la copie part de k0 × NP comme avec TILED_B. Sans l'essai, en lignes à k × NP
// + j × 16 au pas NP.
TEST_CASE("Réseau : poids coopmat en colonnes, mêmes valeurs aux indices que lit le noyau",
          "[vk_backend][conv][weights_columns]") {
  for (const auto& [cout, cin, k] : {std::tuple<std::int64_t, std::int64_t, std::int64_t>{64, 64, 3},
                                     {40, 20, 3},
                                     {8, 48, 1},
                                     {192, 96, 3}}) {
    INFO(cout << " ← " << cin << ", " << k << " × " << k);
    const kirari::lower::Tensor w = random_weights(cout, cin, k, static_cast<unsigned>(cout + cin));
    const auto cinp = static_cast<std::uint32_t>((cin + 15) / 16 * 16);
    const auto np = static_cast<std::uint32_t>((cout + 15) / 16 * 16);
    const std::vector<std::byte> rows = vk::net::matrix_weights(w, cinp, np);
    const std::vector<std::byte> cols = vk::net::matrix_weights_columns(w, cinp, np);
    REQUIRE(cols.size() == rows.size());
    const std::size_t kk = static_cast<std::size_t>(k * k) * cinp;
    bool same = true;
    for (std::size_t k16 = 0; k16 < kk; k16 += 16) {
      for (std::uint32_t j = 0; j < np / 16; ++j)
        same = same && same_tile(rows, (k16 * np) + (j * 16), np, cols, (k16 * np) + (j * 256));
    }
    CHECK(same);
    // Les mêmes tuiles que matrix_weights_tiled, chacune transposée.
    const std::vector<std::byte> tiled = vk::net::matrix_weights_tiled(w, cinp, np);
    CHECK(same_tile(tiled, 0, 16, cols, 0));
  }
}

// net_conv_cn_wino_f16.comp lit chaque tuile à tile × 256 au pas 16 ; la porte, en lignes à k × C + j × 16 au
// pas C, en colonnes à (k / 16 × NT + j) × 256.
TEST_CASE("Réseau : poids cN_wino et de la porte en colonnes, mêmes valeurs aux indices du noyau",
          "[vk_backend][conv][weights_columns]") {
  for (const std::uint32_t c : vk::net::detail::kWinoChannels) {
    INFO(c << " canaux");
    const kirari::lower::Tensor w = random_weights(c, c, 3, c);
    const std::vector<std::byte> rows = vk::net::detail::cn_wino_weights(w);
    const std::vector<std::byte> cols = vk::net::detail::cn_wino_weights(w, true);
    REQUIRE(cols.size() == rows.size());
    bool same = true;
    for (std::size_t tile = 0; tile < rows.size() / 512; ++tile)
      same = same && same_tile(rows, tile * 256, 16, cols, tile * 256);
    CHECK(same);
    const kirari::lower::Tensor g = random_weights(c, c, 1, c + 1);
    const std::vector<std::byte> gate_rows = vk::net::matrix_weights(g, c, c);
    const std::vector<std::byte> gate_cols = vk::net::matrix_weights_columns(g, c, c);
    const std::uint32_t nt = c / 16;
    bool gate_same = true;
    for (std::uint32_t k = 0; k < c; k += 16) {
      for (std::uint32_t j = 0; j < nt; ++j)
        gate_same =
            gate_same && same_tile(gate_rows, (k * c) + (j * 16), c, gate_cols, ((k / 16 * nt) + j) * 256);
    }
    CHECK(gate_same);
  }
}

// Avec l'essai : B_COLS posé (constante 41 de coopmat, 40 de cN_wino), poids en colonnes, ni jumeaux « _tb »
// ; sans lui, le programme d'avant (pas de constante de plus).
TEST_CASE("Réseau : poids en colonnes abaissés seulement sur essai", "[vk_backend][conv][weights_columns]") {
  const kirari::lower::Graph graph = build(matrix_model(64));
  for (std::size_t node = 0; node < graph.nodes.size(); ++node) {
    if (graph.nodes[node].op != kirari::lower::OpKind::Conv) continue;
    const auto rows_options = require_value(vk::net::candidates(graph, node, rdna3_target(false)));
    const auto cols_options = require_value(vk::net::candidates(graph, node, rdna3_target(true)));
    CHECK(std::ranges::none_of(cols_options, [](const vk::net::KernelChoice& c) {
      return (c.variant == "coopmat" || c.variant == "coopmat_acc16") &&
             vk::net::detail::matrix_tuning(c).tiled_b == 1;
    }));
    for (const vk::net::KernelChoice& option : cols_options) {
      if (!is_matrix(option) || !std::ranges::contains(rows_options, option)) continue;
      std::string tuning;
      for (const std::uint32_t t : option.tuning) tuning += " " + std::to_string(t);
      INFO("nœud " << node << " : " << option.variant << tuning);
      std::vector<vk::net::KernelChoice> choices =
          require_value(vk::net::default_choices(graph, rdna3_target(false)));
      choices[node] = option;
      const vk::net::Program a = require_value(vk::net::lower(graph, choices, rdna3_target(false)));
      const vk::net::Program b = require_value(vk::net::lower(graph, choices, rdna3_target(true)));
      const auto da = dispatches_of(a, node);
      const auto db = dispatches_of(b, node);
      REQUIRE(da.size() == db.size());
      REQUIRE_FALSE(da.empty());
      const bool wino = vk::net::detail::cn_wino_channels(option.variant).has_value();
      const std::size_t b_cols = wino ? 40 : 41;
      CHECK(da[0]->constants.size() == b_cols);
      REQUIRE(db[0]->constants.size() == b_cols + 1);
      CHECK(db[0]->constants[b_cols] == 1U);
      CHECK(std::equal(da[0]->constants.begin(), da[0]->constants.end(), db[0]->constants.begin()));
      CHECK(da[0]->shader == db[0]->shader);
      CHECK(da[0]->groups == db[0]->groups);
      const kirari::lower::Tensor& w = graph.tensors[graph.nodes[node].inputs[kirari::lower::kConvW]];
      const std::vector<std::byte>& blob = b.blobs[db[0]->bindings[1].index];
      if (wino) {
        CHECK(blob == vk::net::detail::cn_wino_weights(w, true));
      } else {
        const auto cinp = static_cast<std::uint32_t>((w.dims[1] + 15) / 16 * 16);
        const auto np = static_cast<std::uint32_t>((w.dims[0] + 15) / 16 * 16);
        CHECK(blob == vk::net::matrix_weights_columns(w, cinp, np));
      }
      for (std::size_t d = 1; d < da.size(); ++d) CHECK(*da[d] == *db[d]);  // la somme des tranches de K
    }
  }
}

// RDNA 3 garde une somme float16 par registre : 48 et 64 canaux en une part ne sont plus proposés.
TEST_CASE("Réseau : cN_wino sans les réglages qui déversent sur RDNA 3",
          "[vk_backend][conv][weights_columns]") {
  for (const auto& [c, kept] : {std::pair<std::uint32_t, std::size_t>{64, 4}, {48, 2}, {32, 4}, {16, 2}}) {
    INFO(c << " canaux");
    const kirari::lower::Graph graph = build(matrix_model(c));
    vk::net::Target wide = rdna3_target(false);
    vk::net::Target packed = wide;
    packed.matrix_f16_sums_wide = false;
    std::size_t node = 0;
    while (node < graph.nodes.size() && !vk::net::detail::cn_wino_eligible(graph, graph.nodes[node], packed))
      ++node;
    REQUIRE(node < graph.nodes.size());
    std::vector<vk::net::KernelChoice> on_wide;
    std::vector<vk::net::KernelChoice> on_packed;
    vk::net::detail::add_cn_wino_candidates(graph, graph.nodes[node], wide, on_wide);
    vk::net::detail::add_cn_wino_candidates(graph, graph.nodes[node], packed, on_packed);
    CHECK(on_wide.size() == kept);
    for (const vk::net::KernelChoice& k : on_wide) {
      CHECK(c / 16 / k.tuning[1] <= 2U);
      CHECK(std::ranges::contains(on_packed, k));
    }
    if (c >= 48) CHECK(on_packed.size() > on_wide.size());
  }
}

// Sur un appareil à matrices coopératives : chaque variante matricielle avec et sans l'essai, sorties
// identiques au bit près (mêmes produits, même ordre).
TEST_CASE("Réseau : poids en colonnes, sortie identique au bit près sur l'appareil",
          "[vk_backend][net][conv][weights_columns]") {
  NetRig rig = make_net_rig();
  if (!rig.target.matrix_units) {
    WARN("pas de matrices coopératives sur " << rig.context->caps().device_name
                                             << " : poids en colonnes non exécutés ici");
    return;
  }
  for (const std::int64_t c : {48, 64}) {
    INFO(c << " canaux");
    const kirari::lower::Graph graph = build(matrix_model(c));
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {1, 16, 13, 37}, 41)}};
    vk::net::Target rows = rig.target;
    rows.weights_columns = false;
    vk::net::Target cols = rows;
    cols.weights_columns = true;
    const std::vector<vk::net::KernelChoice> defaults = require_value(vk::net::default_choices(graph, rows));
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      for (const vk::net::KernelChoice& option : require_value(vk::net::candidates(graph, k, cols))) {
        if (!is_matrix(option)) continue;
        std::vector<vk::net::KernelChoice> choices = defaults;
        choices[k] = option;
        std::string tuning;
        for (const std::uint32_t t : option.tuning) tuning += " " + std::to_string(t);
        INFO("nœud " << k << " : " << option.variant << tuning);
        rig.target = rows;
        const auto a = run_on_device(rig, graph, inputs, choices);
        rig.target = cols;
        const auto b = run_on_device(rig, graph, inputs, choices);
        REQUIRE(a.size() == b.size());
        for (std::size_t o = 0; o < a.size(); ++o) CHECK(fingerprint(a[o].f) == fingerprint(b[o].f));
      }
    }
  }
}
