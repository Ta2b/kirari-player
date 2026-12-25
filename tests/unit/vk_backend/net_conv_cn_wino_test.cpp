// The cN_wino variants (vertical Winograd F(2,3) of the 3 × 3 from 16 to 64 channels, net/conv_cn_wino.h):
// offered only for their Convs and where tiles with float16 sums exist; shared memory counted by the host
// equal to that of the SPIR-V module of each width; transformed weights that give back the direct Conv; on a
// device that has these tiles, their outputs against the interpreter (residual, SPAN's gate, incomplete image
// borders).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/conv_cn_wino.h"
#include "gpu/vulkan/backend/net/conv_gate.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "kernels/ref/half.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "spirv_shared.h"
#include "test_models.h"
#include "worse.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;
using kirari::test::worse;

namespace {

kirari::lower::Graph build(const ModelBuilder& model) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(model.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// 3 × 3 Conv 16 → c + Relu, 3 × 3 Conv c → c + Relu, 3 × 3 Conv c → c + residual, then SPAN's gate ((c3 + r1)
// × (sigmoid(c3) − 0.5)): the last two read Nhwc16.
ModelBuilder body_model(std::int64_t c, std::int64_t h, std::int64_t w) {
  ModelBuilder m;
  m.input("x", {1, 16, h, w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {c, 16, 3, 3}, true, 31);
  add_weight(m, "b1", {c}, true, 32);
  add_weight(m, "w2", {c, c, 3, 3}, true, 33, 0.1F);
  add_weight(m, "b2", {c}, true, 34);
  add_weight(m, "w3", {c, c, 3, 3}, true, 35, 0.1F);
  add_weight(m, "b3", {c}, true, 36);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Relu", {"c2"}, {"r2"});
  m.node("Conv", {"r2", "w3", "b3"}, {"c3"}, {same}).node("Add", {"c3", "r2"}, {"s3"});
  m.node("Sigmoid", {"s3"}, {"g"}).output("s3", kirari::lower::onnx::kFloat16);
  m.output("g", kirari::lower::onnx::kFloat16);
  return m;
}

// SPAN's end of block: c3 = 3 × 3 Conv, then (c3 + r2) × sigmoid(1 × 1 Conv (c3)), which the optimizer stores
// as a 1 × 1 Conv with a gate; a 3 × 3 reads the gate's output again (the memory plan must not store it on
// r2).
ModelBuilder gate_model(std::int64_t h, std::int64_t w, std::int64_t c = 64) {
  ModelBuilder m;
  m.input("x", {1, 16, h, w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {c, 16, 3, 3}, true, 51);
  add_weight(m, "b1", {c}, true, 52);
  add_weight(m, "w2", {c, c, 3, 3}, true, 53, 0.1F);
  add_weight(m, "b2", {c}, true, 54);
  add_weight(m, "w3", {c, c, 3, 3}, true, 55, 0.1F);
  add_weight(m, "b3", {c}, true, 56);
  add_weight(m, "w4", {c, c, 1, 1}, true, 57, 0.2F);
  add_weight(m, "b4", {c}, true, 58);
  add_weight(m, "w5", {c, c, 3, 3}, true, 59, 0.1F);
  add_weight(m, "b5", {c}, true, 60);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Relu", {"c2"}, {"r2"});
  m.node("Conv", {"r2", "w3", "b3"}, {"c3"}, {same});
  m.node("Conv", {"c3", "w4", "b4"}, {"c4"}).node("Sigmoid", {"c4"}, {"a"});
  m.node("Add", {"c3", "r2"}, {"s"}).node("Mul", {"s", "a"}, {"g"});
  m.node("Conv", {"g", "w5", "b5"}, {"c5"}, {same}).node("Relu", {"c5"}, {"y"});
  m.output("y", kirari::lower::onnx::kFloat16);
  return m;
}

// gate_model whose gate residual (t, Tanh of c2) is computed after the 3 × 3 that the gate reads (c3).
ModelBuilder late_residual_gate_model(std::int64_t h, std::int64_t w, std::int64_t c = 64) {
  ModelBuilder m;
  m.input("x", {1, 16, h, w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {c, 16, 3, 3}, true, 51);
  add_weight(m, "b1", {c}, true, 52);
  add_weight(m, "w2", {c, c, 3, 3}, true, 53, 0.1F);
  add_weight(m, "b2", {c}, true, 54);
  add_weight(m, "w3", {c, c, 3, 3}, true, 55, 0.1F);
  add_weight(m, "b3", {c}, true, 56);
  add_weight(m, "w4", {c, c, 1, 1}, true, 57, 0.2F);
  add_weight(m, "b4", {c}, true, 58);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Relu", {"c2"}, {"r2"});
  m.node("Conv", {"r2", "w3", "b3"}, {"c3"}, {same});
  m.node("Tanh", {"c2"}, {"t"});
  m.node("Conv", {"c3", "w4", "b4"}, {"c4"}).node("Sigmoid", {"c4"}, {"a"});
  m.node("Add", {"c3", "t"}, {"s"}).node("Mul", {"s", "a"}, {"y"});
  m.output("y", kirari::lower::onnx::kFloat16);
  return m;
}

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

// A Winograd variant of c channels (64: c64_wino, the name from before the generalization).
auto is_wino_of(std::uint32_t c) {
  return [c](const vk::net::KernelChoice& k) { return k.variant == vk::net::detail::cn_wino_variant(c); };
}

std::size_t wino_layers(const kirari::lower::Graph& graph, const vk::net::Target& target,
                        std::uint32_t c = 64) {
  std::size_t count = 0;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k)
    count +=
        std::ranges::any_of(require_value(vk::net::candidates(graph, k, target)), is_wino_of(c)) ? 1U : 0U;
  return count;
}

// The direct 3 × 3 Conv of w ([c][c][3][3]) at (y, x) on a c × h × w image with a zero border, in double.
double direct_conv(const std::vector<float>& w, const std::vector<float>& image, int c, int h, int wd, int o,
                   int y, int x) {
  double sum = 0.0;
  for (int i = 0; i < c; ++i)
    for (int ky = 0; ky < 3; ++ky)
      for (int kx = 0; kx < 3; ++kx) {
        const int iy = y + ky - 1;
        const int ix = x + kx - 1;
        if (iy < 0 || iy >= h || ix < 0 || ix >= wd) continue;
        sum += static_cast<double>(w[static_cast<std::size_t>((((o * c) + i) * 3 + ky) * 3 + kx)]) *
               image[static_cast<std::size_t>(((i * h) + iy) * wd + ix)];
      }
  return sum;
}

}  // namespace

TEST_CASE("Network: c64_wino offered for the 3 × 3 of 64 channels only",
          "[vk_backend][conv][wino64][no_device]") {
  const vk::net::Target target = rtx_target();
  // The first Conv reads the graph's input (16 channels): only the next two.
  CHECK(wino_layers(build(body_model(64, 13, 37)), target) == 2);
  CHECK(wino_layers(build(body_model(48, 13, 37)), target) == 0);
  vk::net::Target f32_sums = target;
  f32_sums.matrix_f16_acc = false;
  CHECK(wino_layers(build(body_model(64, 13, 37)), f32_sums) == 0);
  vk::net::Target wave64 = target;
  wave64.subgroup_size = wave64.subgroup_min = wave64.subgroup_max = 64;
  CHECK(wino_layers(build(body_model(64, 13, 37)), wave64) == 0);
}

TEST_CASE("Network: cN_wino offered at each width, for its own width only",
          "[vk_backend][conv][wino64][no_device]") {
  const vk::net::Target target = rtx_target();
  for (const std::uint32_t c : vk::net::detail::kWinoChannels) {
    INFO(c << " channels");
    const kirari::lower::Graph graph = build(body_model(c, 13, 37));
    // At 16 channels, the first Conv (16 → 16) can be one too if its input arrives in Nhwc16.
    CHECK(wino_layers(graph, target, c) >= 2);
    for (const std::uint32_t other : vk::net::detail::kWinoChannels)
      if (other != c) CHECK(wino_layers(graph, target, other) == 0);
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      for (const vk::net::KernelChoice& option : require_value(vk::net::candidates(graph, k, target))) {
        if (!is_wino_of(c)(option)) continue;
        REQUIRE(option.tuning.size() == 2);
        CHECK((c / 16) % option.tuning[1] == 0);
      }
    }
  }
  // Neither outside the list of widths, nor without float16 sums.
  CHECK(wino_layers(build(body_model(80, 13, 37)), target, 80) == 0);
  vk::net::Target f32_sums = target;
  f32_sums.matrix_f16_acc = false;
  CHECK(wino_layers(build(body_model(48, 13, 37)), f32_sums, 48) == 0);
  // Three parts at 48 channels, like the three warps of the CUDA kernel.
  const kirari::lower::Graph c48 = build(body_model(48, 13, 37));
  bool three = false;
  for (std::size_t k = 0; k < c48.nodes.size(); ++k)
    for (const vk::net::KernelChoice& option : require_value(vk::net::candidates(c48, k, target)))
      three = three || (is_wino_of(48)(option) && option.tuning[1] == 3);
  CHECK(three);
}

TEST_CASE("Network: names of the cN_wino variants and of their modules",
          "[vk_backend][conv][wino64][no_device]") {
  using namespace vk::net::detail;
  CHECK(cn_wino_variant(64) == "c64_wino");
  CHECK(cn_wino_shader(64) == "net_conv_c64_wino_f16");
  for (const std::uint32_t c : kWinoChannels) {
    CHECK(cn_wino_channels(cn_wino_variant(c)) == c);
    CHECK_FALSE(vk::net::spirv::words(cn_wino_shader(c)).empty());
  }
  for (const std::string_view other : {"c24_wino", "c80_wino", "c048_wino", "winograd_f16p", "c_wino", "c64"})
    CHECK_FALSE(cn_wino_channels(other).has_value());
}

TEST_CASE("Network: c64_wino shared memory equal to that of its SPIR-V module",
          "[vk_backend][conv][wino64][no_device]") {
  for (const std::uint32_t channels : vk::net::detail::kWinoChannels) {
    const std::span<const std::uint32_t> words =
        vk::net::spirv::words(vk::net::detail::cn_wino_shader(channels));
    REQUIRE_FALSE(words.empty());
    for (const std::uint32_t pairs : {1U, 2U}) {
      INFO(channels << " channels, " << pairs << " pairs");
      const std::map<std::uint32_t, std::uint32_t> c{
          {30, pairs}, {31, pairs * 64}, {32, channels == 64 ? 2U : 1U}};
      CHECK(spirv_shared_bytes(words, c).value_or(0) ==
            vk::net::detail::cn_wino_shared_bytes(channels, pairs));
    }
    CHECK(vk::net::detail::cn_wino_shared_bytes(channels, 2) <= rtx_target().max_shared_memory);
  }
}

// The transformed weights, read back like the kernel (tile [dx × 4 + p][input / 16][output / 16], row =
// input), applied to the transformed rows v0…v3 of a column, give back the direct Conv on two rows.
TEST_CASE("Network: transformed weights of cN_wino against the direct Conv",
          "[vk_backend][conv][wino64][no_device]") {
  constexpr int kH = 6;
  constexpr int kW = 5;
  for (const std::uint32_t c : vk::net::detail::kWinoChannels) {
    INFO(c << " channels");
    std::mt19937 rng(c);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    kirari::lower::Tensor w;
    w.kind = kirari::lower::TensorKind::Constant;
    w.dims = {c, c, 3, 3};
    w.known = true;
    w.value.f.resize(static_cast<std::size_t>(c) * c * 9);
    for (float& v : w.value.f) v = 0.1F * uniform(rng);
    std::vector<float> image(static_cast<std::size_t>(c) * kH * kW);
    for (float& v : image) v = uniform(rng);
    const std::vector<std::byte> blob = vk::net::detail::cn_wino_weights(w);
    REQUIRE(blob.size() == static_cast<std::size_t>(12) * c * c * 2);
    const std::uint32_t tiles = c / 16;
    const auto u = [&](std::uint32_t dx, std::uint32_t p, std::uint32_t i, std::uint32_t o) {
      const std::size_t tile = (((dx * 4 + p) * tiles + i / 16) * tiles) + o / 16;
      std::uint16_t bits = 0;
      std::memcpy(&bits, blob.data() + ((tile * 256) + ((i % 16) * 16) + (o % 16)) * 2, 2);
      return static_cast<double>(kirari::kernels::ref::half_to_float(bits));
    };
    const auto at = [&](std::uint32_t i, int y, int x) {
      if (y < 0 || y >= kH || x < 0 || x >= kW) return 0.0;
      return static_cast<double>(image[static_cast<std::size_t>(((static_cast<int>(i) * kH) + y) * kW + x)]);
    };
    double worst = 0.0;
    for (int y0 = 0; y0 < kH; y0 += 2) {
      for (int x = 0; x < kW; ++x) {
        for (std::uint32_t o = 0; o < c; ++o) {
          std::array<double, 4> m{};
          for (std::uint32_t dx = 0; dx < 3; ++dx) {
            const int ix = x + static_cast<int>(dx) - 1;
            for (std::uint32_t i = 0; i < c; ++i) {
              const double d0 = at(i, y0 - 1, ix);
              const double d1 = at(i, y0, ix);
              const double d2 = at(i, y0 + 1, ix);
              const double d3 = at(i, y0 + 2, ix);
              const std::array<double, 4> v{d0 - d2, d1 + d2, d2 - d1, d1 - d3};
              for (std::uint32_t p = 0; p < 4; ++p) m[p] += v[p] * u(dx, p, i, o);
            }
          }
          const double y_top = m[0] + m[1] + m[2];
          const double y_bottom = m[1] - m[2] - m[3];
          worst = worse(worst, std::abs(y_top - direct_conv(w.value.f, image, static_cast<int>(c), kH, kW,
                                                            static_cast<int>(o), y0, x)));
          worst = worse(worst, std::abs(y_bottom - direct_conv(w.value.f, image, static_cast<int>(c), kH, kW,
                                                               static_cast<int>(o), y0 + 1, x)));
        }
      }
    }
    // Only the float16 rounding of the transformed weights separates the two: much less than 1 %.
    CHECK(worst < 5e-3);
  }
}

TEST_CASE("Network: the SPAN gate fused into the c64_wino 3 × 3 before it",
          "[vk_backend][conv][wino64][no_device]") {
  for (const std::uint32_t c : vk::net::detail::kWinoChannels) {
    INFO(c << " channels");
    const kirari::lower::Graph graph = build(gate_model(13, 37, c));
    const vk::net::Target target = rtx_target();
    std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
    std::size_t wino = 0;
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      const auto options = require_value(vk::net::candidates(graph, k, target));
      const auto found = std::ranges::find_if(options, is_wino_of(c));
      if (found == options.end()) continue;
      choices[k] = *found;
      ++wino;
    }
    // c2, c3 and c5; at 16 channels, c1 too if its input arrives in Nhwc16.
    CHECK(wino >= 3);
    const vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
    // One Conv less to emit: the gate, computed by c3 (constant 35 at 1).
    CHECK(program.dispatches.size() + 1 == graph.nodes.size());
    const std::string shader = vk::net::detail::cn_wino_shader(c);
    const auto fused = std::ranges::count_if(program.dispatches, [&](const vk::net::Dispatch& d) {
      return d.shader == shader && d.constants.size() == 40 && d.constants[35] == 1U;
    });
    CHECK(fused == 1);
  }
}

// The fused dispatch runs at the 3 × 3's rank: a gate whose residual is written after it is not fused.
TEST_CASE("Network: the SPAN gate is not fused when its residual comes after the 3 × 3",
          "[vk_backend][conv][wino64][no_device]") {
  const auto gated_convs = [](const kirari::lower::Graph& graph) {
    const std::vector<kirari::lower::Alias> aliases(graph.tensors.size());
    std::size_t count = 0;
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      if (graph.nodes[k].op != kirari::lower::OpKind::Conv) continue;
      if (vk::net::detail::fused_gate(graph, k, aliases)) ++count;
    }
    return count;
  };
  REQUIRE(gated_convs(build(gate_model(13, 37))) == 1);
  const kirari::lower::Graph late = build(late_residual_gate_model(13, 37));
  REQUIRE(std::ranges::any_of(late.nodes, [](const kirari::lower::Node& n) {
    const auto* attrs = std::get_if<kirari::lower::ConvAttrs>(&n.attrs);
    return attrs != nullptr && attrs->epilogue.gate;
  }));
  CHECK(gated_convs(late) == 0);
}

// float16 sums: coopmat_acc16's tolerance, wider than kFp16.
TEST_CASE("Network: c64_wino against the interpreter on the device", "[vk_backend][net][conv][wino64]") {
  NetRig rig = make_net_rig();
  if (!rig.target.matrix_f16_acc) {
    SKIP("no tiles with float16 sums on " << rig.context->caps().device_name
                                          << ": the cN_wino variants are not run here");
  }
  constexpr Tolerance kSums16{.rtol = 2e-2F, .atol = 1e-2F};
  for (const std::uint32_t c : vk::net::detail::kWinoChannels) {
    for (const auto& [h, w, gated] : {std::tuple<std::int64_t, std::int64_t, bool>{13, 37, false},
                                      {8, 64, false},
                                      {5, 3, false},
                                      {13, 37, true},
                                      {6, 32, true}}) {
      INFO(c << " channels, " << h << " × " << w << (gated ? ", gate" : ""));
      const kirari::lower::Graph graph = build(gated ? gate_model(h, w, c) : body_model(c, h, w));
      const std::vector<kirari::lower::NamedValue> inputs{
          {"x", test_values(kirari::lower::DataType::F16, {1, 16, h, w}, 41)}};
      const auto defaults = require_value(vk::net::default_choices(graph, rig.target));
      for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
        for (const vk::net::KernelChoice& option : require_value(vk::net::candidates(graph, k, rig.target))) {
          if (!is_wino_of(c)(option)) continue;
          std::vector<vk::net::KernelChoice> choices = defaults;
          choices[k] = option;
          INFO("node " << k << ": " << option.tuning[0] << " pairs, " << option.tuning[1] << " parts");
          check_graph(rig, graph, inputs, kSums16, choices);
        }
      }
      // All eligible layers at once: the gate fused between two cN_wino.
      std::vector<vk::net::KernelChoice> all = defaults;
      for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
        const auto options = require_value(vk::net::candidates(graph, k, rig.target));
        if (const auto found = std::ranges::find_if(options, is_wino_of(c)); found != options.end())
          all[k] = *found;
      }
      check_graph(rig, graph, inputs, kSums16, all);
    }
  }
}
