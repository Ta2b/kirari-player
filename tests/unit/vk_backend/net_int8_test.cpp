// INT8 graphs (fused INT8 Q/DQ pairs, lower/onnx_int8.h) under the network engine: the direct float kernel
// rounds to the INT8 grid like the interpreter; the coopmat_int8 variant (net_conv_coopmat_int8.glsl) is
// offered where the driver advertises s8 → s32 tiles, lowered with its integers and scales, and, on a device
// that has them, gives what the direct kernel gives on the same float16 input.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/conv_dot4.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "kernels/ref/half.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/int8.h"
#include "lower/int8_weights.h"
#include "lower/ops.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

constexpr float kInScale = 0.02F;

kirari::lower::Graph build(const ModelBuilder& model) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(model.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// Weights on the INT8 grid with one scale per output channel (amax / 127), in float16 if half.
std::vector<float> int8_weights(const std::vector<std::int64_t>& dims, std::size_t seed, bool half) {
  std::size_t count = 1;
  for (const std::int64_t d : dims) count *= static_cast<std::size_t>(d);
  std::vector<float> w = weights(count, seed, 0.3F);
  const std::size_t per = count / static_cast<std::size_t>(dims[0]);
  for (std::size_t c = 0; c < static_cast<std::size_t>(dims[0]); ++c) {
    float amax = 0.0F;
    for (std::size_t k = c * per; k < (c + 1) * per; ++k) amax = std::max(amax, std::abs(w[k]));
    const float s = amax / 127.0F;
    for (std::size_t k = c * per; k < (c + 1) * per; ++k) {
      w[k] = kirari::lower::round_to_int8(w[k] / s) * s;
      if (half) w[k] = kirari::kernels::ref::round_to_half(w[k]);
    }
  }
  return w;
}

// 3 × 3 Conv + Relu, then FakeQuantInt8 and 3 × 3 Conv with INT8 weights: the second reads, in Nhwc16, its
// input rounded to the INT8 grid (ConvAttrs::in_quant, quant_grid Int8).
ModelBuilder int8_chain(bool half, std::int64_t channels) {
  ModelBuilder m;
  const std::int32_t type = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  m.input("x", {1, channels, 10, 12}, type);
  add_weight(m, "w1", {channels, channels, 3, 3}, half, 81);
  add_weight(m, "b1", {channels}, half, 82);
  const std::vector<std::int64_t> w2_dims{channels, channels, 3, 3};
  const std::vector<float> w2 = int8_weights(w2_dims, 83, half);
  if (half) {
    m.initializer(kirari::lower::test::tensor_f16("w2", w2_dims, w2));
    m.initializer(kirari::lower::test::tensor_f16("s", {}, std::vector<float>{kInScale}));
  } else {
    m.initializer(kirari::lower::test::tensor_f32("w2", w2_dims, w2));
    m.initializer(kirari::lower::test::tensor_f32("s", {}, std::vector<float>{kInScale}));
  }
  add_weight(m, "b2", {channels}, half, 84);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("FakeQuantInt8", {"r1", "s"}, {"q1"}, {}, kirari::lower::kInternalDomain);
  m.node("Conv", {"q1", "w2", "b2"}, {"y"}, {same}).output("y", type);
  return m;
}

// The index of the graph's quantized Conv.
std::size_t quantized_conv(const kirari::lower::Graph& graph) {
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto* attrs = std::get_if<kirari::lower::ConvAttrs>(&graph.nodes[k].attrs);
    if (attrs != nullptr && attrs->in_quant > 0.0F) return k;
  }
  FAIL("quantized Conv missing");
  return 0;
}

bool has_variant(const std::vector<vk::net::KernelChoice>& options, std::string_view variant) {
  return std::ranges::any_of(options, [&](const vk::net::KernelChoice& c) { return c.variant == variant; });
}

}  // namespace

TEST_CASE("Network: FakeQuantInt8 alone and Conv rounded to INT8, direct kernel against the interpreter",
          "[vk_backend][net][int8]") {
  NetRig rig = make_net_rig();
  ModelBuilder m;
  m.input("x", {1, 6, 10, 12});
  add_weight(m, "w1", {8, 6, 3, 3}, false, 71, 0.3F);
  add_weight(m, "b1", {8}, false, 72);
  add_weight(m, "w2", {8, 8, 1, 1}, false, 73, 0.3F);
  m.initializer(kirari::lower::test::tensor_f32("s1", {}, std::vector<float>{0.02F}));
  m.initializer(kirari::lower::test::tensor_f32("s2", {}, std::vector<float>{0.05F}));
  m.initializer(kirari::lower::test::tensor_f32("s3", {}, std::vector<float>{0.01F}));
  m.node("FakeQuantInt8", {"x", "s1"}, {"xq"}, {}, kirari::lower::kInternalDomain);
  m.node("Conv", {"xq", "w1", "b1"}, {"t1"}, {attr_ints("pads", {1, 1, 1, 1})});
  m.node("FakeQuantInt8", {"t1", "s2"}, {"t1q"}, {}, kirari::lower::kInternalDomain);
  m.node("Conv", {"t1q", "w2"}, {"t2"});
  m.node("Add", {"t2", "t1q"}, {"sum"});
  m.node("Relu", {"sum"}, {"r"});
  m.node("FakeQuantInt8", {"r", "s3"}, {"y"}, {},
         kirari::lower::kInternalDomain);  // read by the graph's output: a separate node
  m.output("y");
  const kirari::lower::Graph graph = build(m);
  std::size_t quantized = 0;
  for (const kirari::lower::Node& node : graph.nodes) {
    const auto* attrs = std::get_if<kirari::lower::ConvAttrs>(&node.attrs);
    if (attrs == nullptr || !(attrs->in_quant > 0.0F || attrs->out_quant > 0.0F)) continue;
    ++quantized;
  }
  REQUIRE(quantized == 1);
  CHECK(std::ranges::count(graph.nodes, kirari::lower::OpKind::FakeQuantInt8, &kirari::lower::Node::op) == 1);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 6, 10, 12}, 74)}};
  const std::vector<vk::net::KernelChoice> defaults =
      require_value(vk::net::default_choices(graph, rig.target));
  check_graph(rig, graph, inputs, kFp32, defaults);
  // Each variant of each Conv, the others keeping theirs.
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(vk::net::candidates(graph, k, rig.target));
    for (std::size_t c = 1; c < options.size(); ++c) {
      std::vector<vk::net::KernelChoice> choices = defaults;
      choices[k] = options[c];
      INFO("node " << k << ": " << options[c].variant);
      check_graph(rig, graph, inputs, kFp32, choices);
    }
  }
}

TEST_CASE("Network: coopmat_int8 variant offered on INT8 tiles and lowered with its integers",
          "[vk_backend][net][int8]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = build(int8_chain(true, 16));
  const std::size_t conv = quantized_conv(graph);
  const auto& attrs = std::get<kirari::lower::ConvAttrs>(graph.nodes[conv].attrs);
  const float in_scale = kirari::kernels::ref::round_to_half(kInScale);  // the float16 model's scale
  REQUIRE(attrs.in_quant == in_scale);
  vk::net::Target target = rig.target;
  target.f16_storage = true;
  target.matrix_units = true;
  if (target.subgroup_size == 0) target.subgroup_size = 32;
  target.matrix_i8 = false;
  auto options = require_value(vk::net::candidates(graph, conv, target));
  CHECK_FALSE(has_variant(options, "coopmat_int8"));
  CHECK_FALSE(has_variant(options, "coopmat"));  // a quantized Conv does not go through the float16 tiles
  target.matrix_i8 = true;
  options = require_value(vk::net::candidates(graph, conv, target));
  REQUIRE(has_variant(options, "coopmat_int8"));
  CHECK(options.front().variant == "direct");  // the direct kernel stays the default choice

  const auto chosen =
      std::ranges::find(options, std::string("coopmat_int8"), &vk::net::KernelChoice::variant);
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  choices[conv] = *chosen;
  const vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
  const auto d =
      std::ranges::find(program.dispatches, static_cast<std::uint32_t>(conv), &vk::net::Dispatch::node);
  REQUIRE(d != program.dispatches.end());
  CHECK(d->shader == "net_conv_coopmat_int8_f16");
  // IN_Q then OUT_Q last.
  CHECK(std::bit_cast<float>(d->constants[d->constants.size() - 2]) == in_scale);
  CHECK(std::bit_cast<float>(d->constants.back()) == 0.0F);
  // Weights: [ky][kx][cin][cout rounded to 16] as INT8 integers; bias then IN_Q × scale of each channel.
  const kirari::lower::Tensor& w = graph.tensors[graph.nodes[conv].inputs[kirari::lower::kConvW]];
  const auto recovered = kirari::lower::recover_int8_weights(w.value);
  REQUIRE(recovered);
  const auto& wb = program.blobs[d->bindings[1].index];
  REQUIRE(wb.size() == std::size_t{9} * 16 * 16);
  for (std::size_t co = 0; co < 16; ++co) {
    for (std::size_t ci = 0; ci < 16; ++ci) {
      const std::size_t tap = 4;  // ky = kx = 1
      CHECK(static_cast<std::uint8_t>(wb[(((tap * 16) + ci) * 16) + co]) ==
            recovered->bytes[(((co * 16) + ci) * 9) + tap]);
    }
  }
  const auto& bb = program.blobs[d->bindings[2].index];
  REQUIRE(bb.size() == std::size_t{32} * sizeof(float));
  for (std::size_t co = 0; co < 16; ++co) {
    float scale = 0.0F;
    std::memcpy(&scale, bb.data() + ((16 + co) * sizeof(float)), sizeof(float));
    CHECK(scale == in_scale * recovered->scale[co]);
  }
}

// On a device that has INT8 tiles: the variant gives what the direct kernel gives on the same input. Hidden,
// in the "coopmat" group of the hardware tests (`ctest -L gpu`): lavapipe has no INT8 tiles.
TEST_CASE("Network: coopmat_int8 variant equal to the direct kernel on the device",
          "[.coopmat][vk_backend][net][int8]") {
  NetRig rig = make_net_rig();
  if (!rig.target.matrix_i8)
    SKIP("no INT8 tiles on " << rig.context->caps().device_name
                             << ": the coopmat_int8 variant is not run here");
  const kirari::lower::Graph graph = build(int8_chain(true, 16));
  const std::size_t conv = quantized_conv(graph);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 16, 10, 12}, 85)}};
  const std::vector<vk::net::KernelChoice> defaults =
      require_value(vk::net::default_choices(graph, rig.target));
  const std::vector<kirari::lower::Value> reference = run_on_device(rig, graph, inputs, defaults);
  for (const vk::net::KernelChoice& option : require_value(vk::net::candidates(graph, conv, rig.target))) {
    if (option.variant != "coopmat_int8") continue;
    std::vector<vk::net::KernelChoice> with = defaults;
    with[conv] = option;
    const std::vector<kirari::lower::Value> got = run_on_device(rig, graph, inputs, with);
    REQUIRE(got.size() == reference.size());
    require_close(got[0], reference[0], kFp16, "coopmat_int8 against the direct kernel");
  }
}

TEST_CASE("Network: dot4_int8 variant offered on dot4 products and equal to the direct kernel",
          "[vk_backend][net][int8]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph =
      build(int8_chain(true, 24));  // 24 channels: two packs, the second partial
  const std::size_t conv = quantized_conv(graph);
  vk::net::Target target = rig.target;
  target.f16_storage = true;
  target.int_dot4 = false;
  CHECK_FALSE(has_variant(require_value(vk::net::candidates(graph, conv, target)), "dot4_int8"));
  target.int_dot4 = true;
  const auto options = require_value(vk::net::candidates(graph, conv, target));
  REQUIRE(has_variant(options, "dot4_int8"));
  CHECK(options.front().variant == "direct");
  // Weights: the 16 input channels of an output channel follow each other.
  const std::vector<std::byte> matrix = [] {
    std::vector<std::byte> m(std::size_t{2} * 32 * 16);
    for (std::size_t k = 0; k < m.size(); ++k) m[k] = static_cast<std::byte>(k % 251);
    return m;
  }();
  const std::vector<std::byte> packed = vk::net::detail::dot4_weights(matrix, 2, 32, 16);
  CHECK(packed[((((1 * 2) + 1) * 16 + 5) * 16) + 3] == matrix[(((1 * 32) + 19) * 16) + 5]);

  // On a device that has dot4 products (lavapipe has them, without accelerating them): each setting gives
  // what the direct kernel gives on the same input.
  if (!rig.context->caps().enabled.integer_dot_product || !rig.target.f16_storage)
    SKIP("no dot4 products on " << rig.context->caps().device_name);
  rig.target.int_dot4 = true;
  const vk::net::Target& device = rig.target;
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 24, 10, 12}, 86)}};
  const std::vector<vk::net::KernelChoice> defaults = require_value(vk::net::default_choices(graph, device));
  const std::vector<kirari::lower::Value> reference = run_on_device(rig, graph, inputs, defaults);
  std::size_t tried = 0;
  for (const vk::net::KernelChoice& option : require_value(vk::net::candidates(graph, conv, device))) {
    if (option.variant != "dot4_int8") continue;
    std::vector<vk::net::KernelChoice> with = defaults;
    with[conv] = option;
    const vk::net::Program program = require_value(vk::net::lower(graph, with, device));
    CHECK(std::ranges::any_of(
        program.dispatches, [](const vk::net::Dispatch& d) { return d.shader == "net_conv_dot4_int8_f16"; }));
    const std::vector<kirari::lower::Value> got = run_on_device(rig, graph, inputs, with);
    REQUIRE(got.size() == reference.size());
    INFO("tuning " << option.tuning[0] << " × " << option.tuning[1]);
    require_close(got[0], reference[0], kFp16, "dot4_int8 against the direct kernel");
    ++tried;
  }
  CHECK(tried > 0);
}
