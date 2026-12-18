// The coopmat variant with weights stored by 16 × 16 tiles and its K split (net/conv_matrix.h): candidates,
// lowering, weights read back at the kernel's indices, shared memory of the "_tb" modules equal to the host's
// count. Without cooperative matrices (lavapipe), nothing runs: the lowering is checked on a target that
// advertises them; on a device that has them, each new candidate against the interpreter.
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

// 3x3 Conv + Relu → 3x3 Conv + residual → 1x1 Conv + Sigmoid → LeakyRelu, in float16 (net_conv_test.cpp): the
// second and third Convs read Nhwc16.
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

// An RTX without a GPU: 16 × 16 × 16 tiles with float and float16 sums, subgroups of 32.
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

// The kernel reads tile (k, j) of B, k a multiple of 16, at b_at(k, j) at stride B_STRIDE
// (net_conv_coopmat.glsl); in shared memory, copied as a block from k0 × NP, at bs_at at stride BS_STRIDE
// (uvec4). In both layouts, the same value at each element (r, c) of each tile, and the tiled layout
// contiguous.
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
        // The kernel's two reads: TILED_B = 0 and 1.
        const std::size_t old_at = (k16 * np) + (j * 16);
        const std::size_t new_at = (k16 * np) + (j * 256);
        // SHARED_B: same copy start k0 × NP; the read of row c16 of the step, in halves.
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
    // A tile read is a block of 512 bytes, and the tiles follow each other in the order (k / 16, j).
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
  // Each earlier coopmat candidate has its twin with weights by tiles, and nothing else.
  REQUIRE(tiled.size() == plain.size());
  for (std::size_t i = 0; i < plain.size(); ++i) {
    vk::net::detail::MatrixTuning a = vk::net::detail::matrix_tuning(plain[i]);
    const vk::net::detail::MatrixTuning b = vk::net::detail::matrix_tuning(tiled[i]);
    CHECK(tiled[i].variant == plain[i].variant);
    CHECK(tiled[i].tuning.size() == 8U);
    a.tiled_b = 1;
    CHECK(std::memcmp(&a, &b, sizeof a) == 0);
  }
  // The first coopmat is the one that launches the most subgroups (13 × 17 pixels fill the card at no
  // setting, matrix_fill_first); the earlier setting follows it.
  const auto first = std::ranges::find_if(options, is_matrix);
  CHECK(first->tuning == std::vector<std::uint32_t>{1, 4, 0, 0, 0, 0, 8});
  CHECK(std::next(first)->tuning == std::vector<std::uint32_t>{2, 4});
  // 13 × 17 pixels, 64 channels: the K split offered, without halo, register epilogue or weights by tiles.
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
  // Beyond 256 × 256 pixels, no more K split.
  const kirari::lower::Graph big = build(chain_model(16, 64, 257, 256));
  CHECK(std::ranges::none_of(require_value(vk::net::candidates(big, nth_conv(big, 2), target)), is_split));
}

// The twin with weights by tiles: same constants and same grid, its "_tb" module, its weights stored by
// tiles; the seventh binding empty without K split.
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
  // Eighth setting outside 0 and 1, or nine settings: refused.
  vk::net::KernelChoice bad{.variant = "coopmat", .tuning = {2, 4, 0, 0, 0, 0, 1, 2}};
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  choices[conv] = bad;
  CHECK_FALSE(vk::net::lower(graph, choices, target).has_value());
  choices[conv].tuning = {2, 4, 0, 0, 0, 0, 1, 1, 0};
  CHECK_FALSE(vk::net::lower(graph, choices, target).has_value());
}

// K split: the coopmat Conv writes its raw sums into the work buffer (seventh binding, SPLIT as constant 40,
// the grid in z multiplied), then net_conv_reduce sums them with the epilogue; its constants are those that
// the split direct Conv of the same node would have (shapes, epilogue, DepthToSpace, slices).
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
      CHECK(d[0]->groups[2] == split);  // one image, its 4 channel tiles in one group, split slices
      REQUIRE(d[0]->bindings.size() == 7U);
      CHECK(d[0]->bindings[6].kind == vk::net::BindingKind::Scratch);
      CHECK(d[1]->shader == "net_conv_reduce_f16");
      CHECK(d[1]->bindings[1].kind == vk::net::BindingKind::Scratch);
      CHECK(p.scratch_bytes >= 64ULL * 13 * 17 * split * 4);
      // The same sum as that of the node's split direct Conv.
      const vk::net::Program q =
          lower_with(graph, conv, {.variant = "direct", .tuning = {4, 64, 1, 0, split}}, target);
      const auto r = dispatches_of(q, conv);
      REQUIRE(r.size() == 2U);
      REQUIRE(r[1]->constants.size() == d[1]->constants.size());
      for (std::size_t i = 0; i < r[1]->constants.size(); ++i) {
        if (i == 30 || i == 31) continue;  // quads and group of the direct Conv, which the sum does not use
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
  CHECK(refused({1, 4, 0, 0, 0, 0, 16}));  // more than kMatrixMaxSplit slices
  CHECK(refused({1, 4, 0, 1, 0, 0, 2}));   // register epilogue
  CHECK(refused({1, 4, 0, 0, 1, 0, 2}));   // halo
  // 9 taps × 64 channels in packs of 64: 9 steps, not 16 slices; the 1 × 1 with 64 channels only has one.
  const std::size_t one = nth_conv(graph, 3);
  choices = require_value(vk::net::default_choices(graph, target));
  choices[one] = {.variant = "coopmat", .tuning = {1, 4, 0, 0, 0, 0, 2}};
  CHECK_FALSE(vk::net::lower(graph, choices, target).has_value());
  CHECK(vk::net::detail::matrix_split_fits({.tm = 1, .subgroups = 4, .split = 8}, 9));
  CHECK_FALSE(vk::net::detail::matrix_split_fits({.tm = 1, .subgroups = 4, .split = 8}, 7));
}

// The host's count (matrix_shared_bytes, matrix_halo_shared_bytes) against the declaration of the "_tb"
// modules and their neighbours, K split included (SpecId 40), as the driver evaluates it: SpecId 13 COUT, 30
// TM, 31 WG, 32 SGS, 33 KC, 36 SHARED_B, 38 HALO.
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
          // 32 input channels in one pack of 32: a single window; 64 in two packs: two.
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

// On a device with cooperative matrices: each candidate with weights by tiles and each K split against the
// interpreter. Elsewhere (lavapipe), nothing runs.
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

// On a device with cooperative matrices: each halo tile of a stride-2 3 × 3 against the interpreter, on
// borders that no tile covers entirely (odd output columns and rows, odd input width), and a number of input
// channels that is not a multiple of 16. Elsewhere, nothing runs.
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
    // A 1 × 1 first: the 3 × 3 reads Nhwc16, like the block heads.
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

// The deduced choice on a small grid (matrix_fill_first): the first setting that launches
// kMatrixFillSubgroups subgroups goes first, without K split if it can, otherwise with the shortest; a large
// grid keeps the first. Pure: no device.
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
    // The earlier setting only launched 128: it stays among the candidates, just behind.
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
    // 2,040 pixels in blocks of 64, 12 channel tiles in one group, 4 K slices, 4 subgroups.
    CHECK(d::matrix_subgroups_launched(s, {.tm = 1, .subgroups = 4, .split = 4}) == 32U * 4U * 4U);
    // Channels by pairs of tiles: 6 groups in z.
    CHECK(d::matrix_subgroups_launched(s, {.tm = 2, .subgroups = 2, .ntg = 2}) == 32U * 6U * 2U);
  }
}
