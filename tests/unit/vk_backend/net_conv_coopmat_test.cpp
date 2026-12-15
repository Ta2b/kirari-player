// La variante coopmat aux poids rangés par tuiles de 16 × 16 et sa découpe de K (net/conv_matrix.h) :
// candidats, abaissement, poids relus aux indices du noyau, mémoire partagée des modules « _tb » égale au
// compte de l'hôte. Sans matrices coopératives (lavapipe), rien ne s'exécute : l'abaissement se vérifie sur
// une cible qui les annonce ; sur un appareil qui les a, chaque nouveau candidat contre l'interpréteur.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "spirv_shared.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_float;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

kirari::lower::Graph build(const ModelBuilder& model) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(model.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// Conv 3x3 + Relu → Conv 3x3 + résiduel → Conv 1x1 + Sigmoid → LeakyRelu, en float16 (net_conv_test.cpp) : la
// deuxième et la troisième Conv lisent du Nhwc16.
ModelBuilder chain_model(std::int64_t cin, std::int64_t mid, std::int64_t h = 13, std::int64_t w = 17) {
  ModelBuilder m;
  m.input("x", {1, cin, h, w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {mid, cin, 3, 3}, true, 21);
  add_weight(m, "b1", {mid}, true, 22);
  add_weight(m, "w2", {mid, mid, 3, 3}, true, 23, 0.1F);
  add_weight(m, "b2", {mid}, true, 24);
  add_weight(m, "w3", {8, mid, 1, 1}, true, 25);
  add_weight(m, "b3", {8}, true, 26);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Add", {"c2", "r1"}, {"s2"});
  m.node("Conv", {"s2", "w3", "b3"}, {"c3"}).node("Sigmoid", {"c3"}, {"g3"});
  m.node("LeakyRelu", {"g3"}, {"y"}, {attr_float("alpha", 0.2F)}).output("y", kirari::lower::onnx::kFloat16);
  return m;
}

// Une RTX sans GPU : tuiles 16 × 16 × 16 à sommes float et float16, sous-groupes de 32.
vk::net::Target rtx_target() {
  return {.f16_storage = true,
          .f16_math = true,
          .matrix_units = true,
          .matrix_f16_acc = true,
          .subgroup_size = 32,
          .subgroup_min = 32,
          .subgroup_max = 32,
          .max_shared_memory = 49152,
          .max_workgroup_invocations = 1024};
}

std::size_t nth_conv(const kirari::lower::Graph& graph, std::size_t nth) {
  for (std::size_t k = 0, seen = 0; k < graph.nodes.size(); ++k) {
    if (graph.nodes[k].op == kirari::lower::OpKind::Conv && ++seen == nth) return k;
  }
  FAIL("pas de Conv numéro " << nth);
  return 0;
}

bool is_matrix(const vk::net::KernelChoice& c) {
  return c.variant == "coopmat" || c.variant == "coopmat_acc16";
}

bool is_tiled(const vk::net::KernelChoice& c) {
  return is_matrix(c) && vk::net::detail::matrix_tuning(c).tiled_b == 1;
}

bool is_split(const vk::net::KernelChoice& c) {
  return is_matrix(c) && vk::net::detail::matrix_tuning(c).split > 1;
}

std::vector<const vk::net::Dispatch*> dispatches_of(const vk::net::Program& program, std::size_t node) {
  std::vector<const vk::net::Dispatch*> out;
  for (const vk::net::Dispatch& d : program.dispatches)
    if (d.node == node) out.push_back(&d);
  return out;
}

vk::net::Program lower_with(const kirari::lower::Graph& graph, std::size_t node,
                            const vk::net::KernelChoice& choice, const vk::net::Target& target) {
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  choices[node] = choice;
  return require_value(vk::net::lower(graph, choices, target));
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

}  // namespace

// Le noyau lit la tuile (k, j) de B, k multiple de 16, à b_at(k, j) au pas B_STRIDE (net_conv_coopmat.glsl) ;
// en mémoire partagée, copiée d'un bloc dès k0 × NP, à bs_at au pas BS_STRIDE (uvec4). Aux deux rangements,
// la même valeur à chaque élément (r, c) de chaque tuile, et le rangement par tuiles contigu.
TEST_CASE("Réseau : poids coopmat par tuiles, mêmes valeurs aux indices que lit le noyau",
          "[vk_backend][conv][coopmat_tb]") {
  for (const auto& [cout, cin, k] : {std::tuple<std::int64_t, std::int64_t, std::int64_t>{64, 64, 3},
                                     {40, 20, 3},
                                     {8, 48, 1},
                                     {192, 96, 3}}) {
    INFO(cout << " ← " << cin << ", " << k << " × " << k);
    const kirari::lower::Tensor w = random_weights(cout, cin, k, static_cast<unsigned>(cout + cin));
    const auto cinp = static_cast<std::uint32_t>((cin + 15) / 16 * 16);
    const auto np = static_cast<std::uint32_t>((cout + 15) / 16 * 16);
    const std::vector<std::byte> rows = vk::net::matrix_weights(w, cinp, np);
    const std::vector<std::byte> tiled = vk::net::matrix_weights_tiled(w, cinp, np);
    REQUIRE(tiled.size() == rows.size());
    const std::size_t kk = static_cast<std::size_t>(k * k) * cinp;
    const std::uint32_t nt = np / 16;
    bool same = true;
    for (std::size_t k16 = 0; k16 < kk; k16 += 16) {
      for (std::uint32_t j = 0; j < nt; ++j) {
        // Les deux lectures du noyau : TILED_B = 0 et 1.
        const std::size_t old_at = (k16 * np) + (j * 16);
        const std::size_t new_at = (k16 * np) + (j * 256);
        // SHARED_B : même début de copie k0 × NP ; la lecture de la ligne c16 de l'étape, en demis.
        const std::size_t c16 = k16 % 64;
        const std::size_t k0 = k16 - c16;
        CHECK(((k0 * np) + (c16 * np) + (j * 256)) == new_at);
        for (std::size_t r = 0; r < 16; ++r) {
          for (std::size_t c = 0; c < 16; ++c)
            same = same && half_at(rows, old_at + (r * np) + c) == half_at(tiled, new_at + (r * 16) + c);
        }
      }
    }
    CHECK(same);
    // Une tuile lue est un bloc de 512 octets, et les tuiles se suivent dans l'ordre (k / 16, j).
    if (nt > 1) CHECK(half_at(tiled, 256) == half_at(rows, 16));
  }
}

TEST_CASE("Réseau : coopmat par tuiles et découpe de K proposées, derrière les autres",
          "[vk_backend][conv][coopmat_tb]") {
  const vk::net::Target target = rtx_target();
  const kirari::lower::Graph graph = build(chain_model(16, 64));
  const std::size_t conv = nth_conv(graph, 2);
  const std::vector<vk::net::KernelChoice> options = require_value(vk::net::candidates(graph, conv, target));
  std::vector<vk::net::KernelChoice> plain;
  std::vector<vk::net::KernelChoice> tiled;
  for (const vk::net::KernelChoice& c : options) {
    if (!is_matrix(c) || is_split(c)) continue;
    (is_tiled(c) ? tiled : plain).push_back(c);
  }
  REQUIRE_FALSE(plain.empty());
  // Chaque candidat coopmat d'avant a son jumeau aux poids par tuiles, et rien d'autre.
  REQUIRE(tiled.size() == plain.size());
  for (std::size_t i = 0; i < plain.size(); ++i) {
    vk::net::detail::MatrixTuning a = vk::net::detail::matrix_tuning(plain[i]);
    const vk::net::detail::MatrixTuning b = vk::net::detail::matrix_tuning(tiled[i]);
    CHECK(tiled[i].variant == plain[i].variant);
    CHECK(tiled[i].tuning.size() == 8U);
    a.tiled_b = 1;
    CHECK(std::memcmp(&a, &b, sizeof a) == 0);
  }
  // Le premier coopmat est celui qui lance le plus de sous-groupes (13 × 17 pixels ne remplissent la carte à
  // aucun réglage, matrix_fill_first) ; le réglage d'avant le suit.
  const auto first = std::ranges::find_if(options, is_matrix);
  CHECK(first->tuning == std::vector<std::uint32_t>{1, 4, 0, 0, 0, 0, 8});
  CHECK(std::next(first)->tuning == std::vector<std::uint32_t>{2, 4});
  // 13 × 17 pixels, 64 canaux : la découpe de K proposée, sans halo ni épilogue en registres ni poids par
  // tuiles.
  const auto splits = std::ranges::count_if(options, is_split);
  CHECK(splits > 0);
  for (const vk::net::KernelChoice& c : options) {
    if (!is_split(c)) continue;
    const vk::net::detail::MatrixTuning t = vk::net::detail::matrix_tuning(c);
    CHECK(t.halo == 0U);
    CHECK(t.direct == 0U);
    CHECK(t.tiled_b == 0U);
    CHECK(t.split <= vk::net::detail::kMatrixMaxSplit);
  }
  // Au-delà de 256 × 256 pixels, plus de découpe de K.
  const kirari::lower::Graph big = build(chain_model(16, 64, 257, 256));
  CHECK(std::ranges::none_of(require_value(vk::net::candidates(big, nth_conv(big, 2), target)), is_split));
}

// Le jumeau aux poids par tuiles : mêmes constantes et même grille, son module « _tb », ses poids rangés par
// tuiles ; le septième binding vide sans découpe de K.
TEST_CASE("Réseau : coopmat par tuiles abaissée, mêmes constantes, son module et ses poids",
          "[vk_backend][conv][coopmat_tb]") {
  const vk::net::Target target = rtx_target();
  const kirari::lower::Graph graph = build(chain_model(16, 48));
  const std::size_t conv = nth_conv(graph, 2);
  for (const char* variant : {"coopmat", "coopmat_acc16"}) {
    for (const std::vector<std::uint32_t>& tuning :
         {std::vector<std::uint32_t>{2, 4}, {2, 4, 1}, {1, 2, 0, 0, 1}, {2, 4, 0, 0, 0, 3}}) {
      const vk::net::KernelChoice plain{.variant = variant, .tuning = tuning};
      vk::net::KernelChoice tiled = plain;
      tiled.tuning.resize(8, 0);
      tiled.tuning[6] = 1;
      tiled.tuning[7] = 1;
      INFO(variant << ", " << tuning.size() << " réglages");
      const vk::net::Program a = lower_with(graph, conv, plain, target);
      const vk::net::Program b = lower_with(graph, conv, tiled, target);
      const auto da = dispatches_of(a, conv);
      const auto db = dispatches_of(b, conv);
      REQUIRE(da.size() == 1U);
      REQUIRE(db.size() == 1U);
      const bool acc16 = std::string(variant) == "coopmat_acc16";
      CHECK(da[0]->shader == (acc16 ? "net_conv_coopmat_acc16" : "net_conv_coopmat_f16"));
      CHECK(db[0]->shader == (acc16 ? "net_conv_coopmat_tb_acc16" : "net_conv_coopmat_tb_f16"));
      CHECK(da[0]->constants == db[0]->constants);
      CHECK(da[0]->groups == db[0]->groups);
      REQUIRE(db[0]->bindings.size() == 7U);
      CHECK(db[0]->bindings[6].kind == vk::net::BindingKind::Dummy);
      const auto& w = b.blobs[db[0]->bindings[1].index];
      CHECK(w == vk::net::matrix_weights_tiled(graph.tensors[graph.nodes[conv].inputs[kirari::lower::kConvW]],
                                               48, 48));
      CHECK(w != a.blobs[da[0]->bindings[1].index]);
    }
  }
  // Huitième réglage hors de 0 et 1, ou neuf réglages : refusés.
  vk::net::KernelChoice bad{.variant = "coopmat", .tuning = {2, 4, 0, 0, 0, 0, 1, 2}};
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  choices[conv] = bad;
  CHECK_FALSE(vk::net::lower(graph, choices, target).has_value());
  choices[conv].tuning = {2, 4, 0, 0, 0, 0, 1, 1, 0};
  CHECK_FALSE(vk::net::lower(graph, choices, target).has_value());
}

// Découpe de K : la Conv coopmat écrit ses sommes brutes dans le tampon de travail (septième binding, SPLIT
// en constante 40, la grille en z multipliée), puis net_conv_reduce les somme avec l'épilogue ; ses
// constantes sont celles qu'aurait la Conv directe découpée du même nœud (formes, épilogue, DepthToSpace,
// tranches).
TEST_CASE("Réseau : découpe de K de coopmat abaissée, puis la somme des tranches",
          "[vk_backend][conv][coopmat_tb]") {
  const vk::net::Target target = rtx_target();
  const kirari::lower::Graph graph = build(chain_model(16, 64));
  const std::size_t conv = nth_conv(graph, 2);
  for (const char* variant : {"coopmat", "coopmat_acc16"}) {
    for (const std::uint32_t split : {2U, 4U, 8U}) {
      INFO(variant << ", " << split << " tranches");
      const vk::net::KernelChoice choice{.variant = variant, .tuning = {1, 4, 0, 0, 0, 0, split}};
      const vk::net::Program p = lower_with(graph, conv, choice, target);
      const auto d = dispatches_of(p, conv);
      REQUIRE(d.size() == 2U);
      CHECK(d[0]->shader.starts_with("net_conv_coopmat_"));
      REQUIRE(d[0]->constants.size() == 41U);
      CHECK(d[0]->constants[40] == split);
      CHECK(d[0]->groups[2] == split);  // une image, ses 4 tuiles de canaux dans un groupe, split tranches
      REQUIRE(d[0]->bindings.size() == 7U);
      CHECK(d[0]->bindings[6].kind == vk::net::BindingKind::Scratch);
      CHECK(d[1]->shader == "net_conv_reduce_f16");
      CHECK(d[1]->bindings[1].kind == vk::net::BindingKind::Scratch);
      CHECK(p.scratch_bytes >= 64ULL * 13 * 17 * split * 4);
      // La même somme que celle de la Conv directe découpée du nœud.
      const vk::net::Program q =
          lower_with(graph, conv, {.variant = "direct", .tuning = {4, 64, 1, 0, split}}, target);
      const auto r = dispatches_of(q, conv);
      REQUIRE(r.size() == 2U);
      REQUIRE(r[1]->constants.size() == d[1]->constants.size());
      for (std::size_t i = 0; i < r[1]->constants.size(); ++i) {
        if (i == 30 || i == 31) continue;  // quads et groupe de la Conv directe, que la somme n'emploie pas
        INFO("constante " << i);
        CHECK(r[1]->constants[i] == d[1]->constants[i]);
      }
      CHECK(r[1]->bindings == d[1]->bindings);
    }
  }
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  const auto refused = [&](std::vector<std::uint32_t> tuning) {
    choices[conv] = {.variant = "coopmat", .tuning = std::move(tuning)};
    return !vk::net::lower(graph, choices, target).has_value();
  };
  CHECK(refused({1, 4, 0, 0, 0, 0, 16}));  // plus de kMatrixMaxSplit tranches
  CHECK(refused({1, 4, 0, 1, 0, 0, 2}));   // épilogue en registres
  CHECK(refused({1, 4, 0, 0, 1, 0, 2}));   // halo
  // 9 prises × 64 canaux en paquets de 64 : 9 étapes, pas 16 tranches ; la 1 × 1 de 64 canaux n'en a qu'une.
  const std::size_t one = nth_conv(graph, 3);
  choices = require_value(vk::net::default_choices(graph, target));
  choices[one] = {.variant = "coopmat", .tuning = {1, 4, 0, 0, 0, 0, 2}};
  CHECK_FALSE(vk::net::lower(graph, choices, target).has_value());
  CHECK(vk::net::detail::matrix_split_fits({.tm = 1, .subgroups = 4, .split = 8}, 9));
  CHECK_FALSE(vk::net::detail::matrix_split_fits({.tm = 1, .subgroups = 4, .split = 8}, 7));
}

// Le compte de l'hôte (matrix_shared_bytes, matrix_halo_shared_bytes) contre la déclaration des modules
// « _tb » et de leurs voisins, découpe de K comprise (SpecId 40), comme le pilote l'évalue : SpecId 13 COUT,
// 30 TM, 31 WG, 32 SGS, 33 KC, 36 SHARED_B, 38 HALO.
TEST_CASE("Réseau : mémoire partagée des modules coopmat par tuiles égale au compte de l'hôte",
          "[vk_backend][conv][coopmat_tb]") {
  for (const char* name : {"net_conv_coopmat_tb_f16", "net_conv_coopmat_tb_acc16", "net_conv_coopmat_f16",
                           "net_conv_coopmat_acc16"}) {
    const std::span<const std::uint32_t> words = vk::net::spirv::words(name);
    REQUIRE_FALSE(words.empty());
    for (const std::uint32_t subgroups : {2U, 4U, 8U}) {
      for (const std::uint32_t tm : {1U, 2U}) {
        for (const std::uint32_t kc : {16U, 64U}) {
          for (const std::uint32_t shared_b : {0U, 1U}) {
            for (const std::uint32_t split : {1U, 4U}) {
              INFO(name << " : " << subgroups << " sous-groupes, tm " << tm << ", kc " << kc << ", B "
                        << shared_b << ", " << split << " tranches");
              const std::map<std::uint32_t, std::uint32_t> c{
                  {13, 64}, {30, tm}, {31, subgroups * 32}, {32, 32}, {33, kc}, {36, shared_b}, {40, split}};
              CHECK(spirv_shared_bytes(words, c).value_or(0) ==
                    vk::net::detail::matrix_shared_bytes(subgroups, tm, kc, shared_b == 1 ? 64 : 0));
            }
          }
        }
        for (const std::uint32_t stride : {1U, 2U}) {
          INFO(name << " : halo, " << subgroups << " sous-groupes, tm " << tm << ", pas " << stride);
          const std::uint32_t hpix =
              vk::net::detail::matrix_halo_pixels(subgroups * tm, 3, 3, 1, 1, stride, stride);
          const std::map<std::uint32_t, std::uint32_t> h{{13, 64},     {16, 3},      {17, 3},
                                                         {18, stride}, {19, stride}, {20, 1},
                                                         {21, 1},      {30, tm},     {31, subgroups * 32},
                                                         {32, 32},     {33, 32},     {38, 1}};
          CHECK(spirv_shared_bytes(words, h).value_or(0) ==
                vk::net::detail::matrix_halo_shared_bytes(subgroups, 32, hpix));
          // 32 canaux d'entrée en un paquet de 32 : une seule fenêtre ; 64 en deux paquets : deux.
          std::map<std::uint32_t, std::uint32_t> one = h;
          one[10] = 32;
          CHECK(spirv_shared_bytes(words, one).value_or(0) ==
                vk::net::detail::matrix_halo_shared_bytes(subgroups, 32, hpix, 1));
          one[10] = 64;
          CHECK(spirv_shared_bytes(words, one).value_or(0) ==
                vk::net::detail::matrix_halo_shared_bytes(subgroups, 32, hpix, 2));
        }
      }
    }
  }
}

// Sur un appareil à matrices coopératives : chaque candidat aux poids par tuiles et chaque découpe de K
// contre l'interpréteur. Ailleurs (lavapipe), rien ne s'exécute.
TEST_CASE("Réseau : coopmat par tuiles et découpe de K contre l'interpréteur sur l'appareil",
          "[vk_backend][net][conv][coopmat_tb]") {
  NetRig rig = make_net_rig();
  if (!rig.target.matrix_units) {
    SKIP("pas de matrices coopératives sur " << rig.context->caps().device_name
                                             << " : poids par tuiles et découpe de K non exécutés ici");
  }
  constexpr Tolerance kSums16{.rtol = 2e-2F, .atol = 1e-2F};
  for (const auto& [cin, mid] : {std::pair<std::int64_t, std::int64_t>{16, 16}, {12, 48}, {16, 64}}) {
    INFO("cin " << cin << ", mid " << mid);
    const kirari::lower::Graph graph = build(chain_model(cin, mid));
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {1, cin, 13, 17}, 32)}};
    const std::vector<vk::net::KernelChoice> defaults =
        require_value(vk::net::default_choices(graph, rig.target));
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      for (const vk::net::KernelChoice& option : require_value(vk::net::candidates(graph, k, rig.target))) {
        if (!is_tiled(option) && !is_split(option)) continue;
        std::vector<vk::net::KernelChoice> choices = defaults;
        choices[k] = option;
        std::string tuning;
        for (const std::uint32_t t : option.tuning) tuning += " " + std::to_string(t);
        INFO("nœud " << k << " : " << option.variant << tuning);
        check_graph(rig, graph, inputs, option.variant == "coopmat_acc16" ? kSums16 : kFp16, choices);
      }
    }
  }
}

// Sur un appareil à matrices coopératives : chaque tuile à halo d'une 3 × 3 de pas 2 contre l'interpréteur,
// sur des bords qu'aucune tuile ne couvre entièrement (colonnes et lignes de sortie impaires, entrée de
// largeur impaire), et un nombre de canaux d'entrée qui n'est pas multiple de 16. Ailleurs, rien ne
// s'exécute.
TEST_CASE("Réseau : tuiles à halo de pas 2 contre l'interpréteur sur l'appareil",
          "[vk_backend][net][conv][coopmat_halo2]") {
  NetRig rig = make_net_rig();
  if (!rig.target.matrix_units) {
    SKIP("pas de matrices coopératives sur " << rig.context->caps().device_name
                                             << " : tuiles à halo de pas 2 non exécutées ici");
  }
  constexpr Tolerance kSums16{.rtol = 2e-2F, .atol = 1e-2F};
  struct Shape {
    std::int64_t cin, cout, h, w;
  };
  for (const Shape s : {Shape{40, 64, 27, 71}, Shape{64, 128, 68, 120}, Shape{28, 48, 34, 61}}) {
    INFO("pas 2, " << s.cin << " → " << s.cout << ", entrée " << s.h << " × " << s.w);
    // Une 1 × 1 d'abord : la 3 × 3 lit du Nhwc16, comme les têtes de bloc.
    ModelBuilder m;
    m.input("x", {1, 3, s.h, s.w}, kirari::lower::onnx::kFloat16);
    add_weight(m, "w0", {s.cin, 3, 1, 1}, true, 50);
    add_weight(m, "w1", {s.cout, s.cin, 3, 3}, true, 51, 0.1F);
    add_weight(m, "b1", {s.cout}, true, 52);
    m.node("Conv", {"x", "w0"}, {"c0"});
    m.node("Conv", {"c0", "w1", "b1"}, {"c1"},
           {attr_ints("pads", {1, 1, 1, 1}), attr_ints("strides", {2, 2})})
        .node("LeakyRelu", {"c1"}, {"y"}, {attr_float("alpha", 0.2F)});
    m.output("y", kirari::lower::onnx::kFloat16);
    const kirari::lower::Graph graph = build(m);
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {1, 3, s.h, s.w}, 33)}};
    const std::vector<vk::net::KernelChoice> defaults =
        require_value(vk::net::default_choices(graph, rig.target));
    const std::size_t conv = nth_conv(graph, 2);
    std::size_t tried = 0;
    for (const vk::net::KernelChoice& option : require_value(vk::net::candidates(graph, conv, rig.target))) {
      if (!is_matrix(option) || vk::net::detail::matrix_tuning(option).halo != 1) continue;
      std::vector<vk::net::KernelChoice> choices = defaults;
      choices[conv] = option;
      std::string tuning;
      for (const std::uint32_t t : option.tuning) tuning += " " + std::to_string(t);
      INFO(option.variant << tuning);
      check_graph(rig, graph, inputs, option.variant == "coopmat_acc16" ? kSums16 : kFp16, choices);
      ++tried;
    }
    CHECK(tried > 0);
  }
}

// Le choix déduit sur une petite grille (matrix_fill_first) : le premier réglage qui lance
// kMatrixFillSubgroups sous-groupes passe devant, sans découpe de K s'il le peut, sinon à la plus courte ;
// une grande grille garde le premier. Pur : aucun appareil.
TEST_CASE("Réseau : coopmat déduit qui remplit la carte sur une petite grille",
          "[vk_backend][conv][coopmat_fill]") {
  namespace d = vk::net::detail;
  const vk::net::Target target = rtx_target();
  const auto shape = [](std::int64_t c, std::int64_t h, std::int64_t w) {
    return d::MatrixShape{.result = {1, c, h, w},
                          .cinp = static_cast<std::uint32_t>(c),
                          .window = vk::net::Window{.kh = 3, .kw = 3, .sh = 1, .sw = 1, .dh = 1, .dw = 1}};
  };
  const auto first_of = [&](const d::MatrixShape& s) {
    std::vector<vk::net::KernelChoice> out;
    d::add_matrix_candidates(target, s, out);
    REQUIRE_FALSE(out.empty());
    return out;
  };

  SECTION("bloc 0 de RIFE 4.25 en 1080p : 192 canaux à 34 × 60") {
    const d::MatrixShape s = shape(192, 34, 60);
    const std::vector<vk::net::KernelChoice> out = first_of(s);
    const d::MatrixTuning t = d::matrix_tuning(out.front());
    CHECK(out.front().variant == "coopmat");
    CHECK(d::matrix_subgroups_launched(s, t) >= d::kMatrixFillSubgroups);
    CHECK(t.split == 8U);
    CHECK(t.halo == 0U);
    // Le réglage d'avant n'en lançait que 128 : il reste parmi les candidats, juste derrière.
    CHECK(d::matrix_subgroups_launched(s, d::matrix_tuning(out[1])) == 128U);
  }
  SECTION("une grande grille garde son premier réglage") {
    const d::MatrixShape s = shape(64, 1080, 1920);
    CHECK(first_of(s).front().tuning == std::vector<std::uint32_t>{2, 4});
  }
  SECTION("bloc 3 de RIFE 4.25 : 64 canaux à 136 × 240, 1 020 sous-groupes, inchangé") {
    const d::MatrixShape s = shape(64, 136, 240);
    const std::vector<vk::net::KernelChoice> out = first_of(s);
    CHECK(out.front().tuning == std::vector<std::uint32_t>{2, 4});
    CHECK(d::matrix_subgroups_launched(s, d::matrix_tuning(out.front())) == 1020U);
  }
  SECTION("le décompte suit la grille du noyau") {
    const d::MatrixShape s = shape(192, 34, 60);
    // 2 040 pixels par blocs de 64, 12 tuiles de canaux en un groupe, 4 tranches de K, 4 sous-groupes.
    CHECK(d::matrix_subgroups_launched(s, {.tm = 1, .subgroups = 4, .split = 4}) == 32U * 4U * 4U);
    // Canaux par paires de tuiles : 6 groupes en z.
    CHECK(d::matrix_subgroups_launched(s, {.tm = 2, .subgroups = 2, .ntg = 2}) == 32U * 6U * 2U);
  }
}
