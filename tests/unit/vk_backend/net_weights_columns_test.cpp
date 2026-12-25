// Matrix weights stored in columns (trial --vk-weights-columns, Target::weights_columns): at the indices that
// net_conv_coopmat.glsl and net_conv_cn_wino_f16.comp read with B_COLS, each tile of B has the same values as
// in the row layout, hence the same products; the lowering changes nothing without the trial; the cN_wino
// settings that spill their registers on RDNA 3 are no longer offered there. On a device with cooperative
// matrices, each variant with and without the trial, bit-identical outputs; elsewhere (lavapipe), nothing
// runs. The instructions saved (ACO, null RADV devices gfx1152 and gfx1201) are in docs/engines.md.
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
#include "gpu/vulkan/backend/tune/deduced.h"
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

// A 3 × 3 from 16 → c, a 3 × 3 from c → c (cN_wino and coopmat), then SPAN's end of block (a 3 × 3 followed
// by a 1 × 1 with a gate, fused into cN_wino), a 1 × 1 from c → 8 (coopmat alone): everything that reads
// weights as a matrix.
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

// An RDNA 3 without a GPU: 16 × 16 × 16 tiles with float and float16 sums, subgroups of 32 or 64.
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

// The kernel's two 16 × 16 tiles read: (r, c) in rows at stride rows_stride from rows_at, in columns at
// stride 16 from cols_at.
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

// net_conv_coopmat.glsl with B_COLS reads tile (k, j) at b_at = k × NP + j × 256 at stride 16, in columns; in
// shared memory (SHARED_B), the copy starts from k0 × NP as with TILED_B. Without the trial, in rows at k ×
// NP + j × 16 at stride NP.
TEST_CASE("Network: coopmat weights in columns, same values at the indices the kernel reads",
          "[vk_backend][conv][weights_columns][no_device]") {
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
    // The same tiles as matrix_weights_tiled, each transposed.
    const std::vector<std::byte> tiled = vk::net::matrix_weights_tiled(w, cinp, np);
    CHECK(same_tile(tiled, 0, 16, cols, 0));
  }
}

// net_conv_cn_wino_f16.comp reads each tile at tile × 256 at stride 16; the gate, in rows at k × C + j × 16
// at stride C, in columns at (k / 16 × NT + j) × 256.
TEST_CASE("Network: cN_wino and gate weights in columns, same values at the kernel's indices",
          "[vk_backend][conv][weights_columns][no_device]") {
  for (const std::uint32_t c : vk::net::detail::kWinoChannels) {
    INFO(c << " channels");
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

// With the trial: B_COLS set (constant 41 of coopmat, 40 of cN_wino), weights in columns, no "_tb" twins;
// without it, the earlier program (no extra constant).
TEST_CASE("Network: column weights lowered only under a trial",
          "[vk_backend][conv][weights_columns][no_device]") {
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
      INFO("node " << node << ": " << option.variant << tuning);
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
      for (std::size_t d = 1; d < da.size(); ++d) CHECK(*da[d] == *db[d]);  // the sum of the K slices
    }
  }
}

// RDNA 3 keeps one float16 sum per register: 48 and 64 channels in one part are no longer offered.
TEST_CASE("Network: cN_wino without the tunings that spill on RDNA 3",
          "[vk_backend][conv][weights_columns][no_device]") {
  for (const auto& [c, kept] : {std::pair<std::uint32_t, std::size_t>{64, 4}, {48, 2}, {32, 4}, {16, 2}}) {
    INFO(c << " channels");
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

// The trial compares two readings of the same weights: the deduced choice keeps its tile, under the shared
// memory of RADV as under that of AMD's Windows driver, which does not hold eight subgroups of four tiles.
TEST_CASE("Network: the deduced tile with weights in rows and in columns",
          "[vk_backend][conv][weights_columns][no_device]") {
  constexpr std::int64_t kChannels = 64;
  constexpr std::uint32_t kHeight = 540;
  constexpr std::uint32_t kWidth = 960;
  const kirari::lower::Graph graph = build(matrix_model(kChannels, kHeight, kWidth));
  std::size_t node = 0;
  while (node < graph.nodes.size() &&
         !vk::net::detail::cn_wino_eligible(graph, graph.nodes[node], rdna3_target(false)))
    ++node;
  REQUIRE(node < graph.nodes.size());
  for (const auto& [shared, subgroups] : {std::pair<std::uint32_t, std::uint32_t>{65536, 8}, {32768, 4}}) {
    for (const bool columns : {false, true}) {
      INFO(shared << " bytes, columns " << columns);
      vk::net::Target target = rdna3_target(columns);
      target.max_shared_memory = shared;
      const auto options = require_value(vk::net::candidates(graph, node, target));
      const vk::net::KernelChoice chosen =
          vk::net::deduced_choice(target, options, std::uint64_t{kHeight} * kWidth, kChannels, kChannels);
      CHECK(chosen.variant == "coopmat");
      std::vector<std::uint32_t> tile{4, subgroups, 0, 0, 1};
      if (!columns) tile.insert(tile.end(), {0U, 1U, 1U});
      CHECK(chosen.tuning == tile);
      vk::net::Lowerer lowerer(graph, target);
      require_ok(lowerer.node(node, chosen));
    }
  }
}

// On a device with cooperative matrices: each matrix variant with and without the trial, bit-identical
// outputs (same products, same order). Hidden, in the "coopmat" group of the hardware tests (`ctest -L gpu`):
// lavapipe has no cooperative matrices, and a WARN then return was counted as passed.
TEST_CASE("Network: column weights, output identical to the bit on the device",
          "[.coopmat][vk_backend][net][conv][weights_columns]") {
  NetRig rig = make_net_rig();
  if (!rig.target.matrix_units)
    SKIP("no cooperative matrices on " << rig.context->caps().device_name << ": column weights not run here");
  for (const std::int64_t c : {48, 64}) {
    INFO(c << " channels");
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
        INFO("node " << k << ": " << option.variant << tuning);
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
