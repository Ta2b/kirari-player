// INT8: rounding, decoding of ONNX INT8 initializers, fusion of Q/DQ pairs into FakeQuantInt8, weights stored
// as integers (DequantizeLinear alone) and weights recovered for the INT8 matrix kernels.
#include "lower/int8.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/ref/half.h"
#include "lower/import.h"
#include "lower/int8_weights.h"
#include "lower/passes.h"
#include "test_util.h"

using namespace kirari::lower;
using namespace kirari::lower::test;

namespace {

constexpr std::int32_t kInt8Type = onnx::kInt8;

// Scalar INT8 zero point (byte 0) in raw_data.
ProtoWriter int8_zero(std::string_view name) {
  return tensor_header(name, kInt8Type, {}).bytes(9, std::string(1, '\0'));
}

// INT8 integers in raw_data (two's complement).
ProtoWriter int8_values(std::string_view name, const std::vector<std::int64_t>& dims,
                        const std::vector<int>& values) {
  std::string raw;
  for (const int v : values) raw.push_back(static_cast<char>(static_cast<std::uint8_t>(v & 0xFF)));
  return tensor_header(name, kInt8Type, dims).bytes(9, raw);
}

ModelBuilder quantized_model(float scale) {
  ModelBuilder m(19);
  m.input("x", {1, 1, 2, 4});
  m.weight("s", {}, {scale}).initializer(int8_zero("zq")).initializer(int8_zero("zd"));
  m.node("QuantizeLinear", {"x", "s", "zq"}, {"q"});
  m.node("DequantizeLinear", {"q", "s", "zd"}, {"y"});
  m.output("y");
  return m;
}

const ConvAttrs& first_conv(const Graph& graph) {
  for (const Node& node : graph.nodes) {
    if (node.op == OpKind::Conv) return std::get<ConvAttrs>(node.attrs);
  }
  FAIL("Conv missing");
  return std::get<ConvAttrs>(graph.nodes[0].attrs);
}

}  // namespace

TEST_CASE("int8: round half to even, saturation to [-128, 127], NaN to 0", "[lower][int8]") {
  CHECK(round_to_int8(0.5F) == 0.0F);
  CHECK(round_to_int8(1.5F) == 2.0F);
  CHECK(round_to_int8(-2.5F) == -2.0F);
  CHECK(round_to_int8(126.6F) == 127.0F);
  CHECK(round_to_int8(300.0F) == 127.0F);
  CHECK(round_to_int8(-128.4F) == -128.0F);
  CHECK(round_to_int8(-1000.0F) == -128.0F);
  CHECK(round_to_int8(std::numeric_limits<float>::infinity()) == 127.0F);
  CHECK(round_to_int8(std::numeric_limits<float>::quiet_NaN()) == 0.0F);
  CHECK(quant_round(0.26F, 0.1F) == round_to_int8(0.26F / 0.1F) * 0.1F);
}

TEST_CASE("int8: a Q/DQ pair becomes a FakeQuantInt8 and computes the rounding", "[lower][int8]") {
  const Graph graph = build(quantized_model(0.05F));
  REQUIRE(graph.nodes.size() == 1);
  CHECK(graph.nodes[0].op == OpKind::FakeQuantInt8);
  const std::vector<float> x = {0.0F, 0.024F, 0.026F, -0.075F, 3.0F, 6.36F, -7.0F, 1.0F};
  const Value y = execute1(graph, {{"x", floats({1, 1, 2, 4}, x)}});
  REQUIRE(y.f.size() == x.size());
  for (std::size_t k = 0; k < x.size(); ++k) {
    INFO(x[k]);
    CHECK(y.f[k] == round_to_int8(x[k] / 0.05F) * 0.05F);
  }
  CHECK(y.f[6] == -128.0F * 0.05F);  // saturated
  CHECK(y.f[5] == 127.0F * 0.05F);
}

TEST_CASE("int8: a DequantizeLinear without a zero after an INT8 QuantizeLinear forms the pair",
          "[lower][int8]") {
  ModelBuilder m(19);
  m.input("x", {1, 1, 2, 4});
  m.weight("s", {}, {0.1F}).initializer(int8_zero("zq"));
  m.node("QuantizeLinear", {"x", "s", "zq"}, {"q"});
  m.node("DequantizeLinear", {"q", "s"}, {"y"});
  m.output("y");
  const Graph graph = build(m);
  CHECK(count_ops(graph, OpKind::FakeQuantInt8) == 1);
}

TEST_CASE("int8: weights stored as per-channel integers fold into q × scale", "[lower][int8]") {
  for (const bool with_zero : {true, false}) {
    ModelBuilder m(19);
    m.input("x", {1, 2, 4, 4});
    const std::vector<int> q = {-128, 127, 5, -3, 0, 64};
    const std::vector<float> scale = {0.01F, 0.1F, 0.002F};
    m.initializer(int8_values("wq", {3, 2, 1, 1}, q)).weight("s", {3}, scale);
    m.initializer(int8_values("z", {3}, {0, 0, 0}));
    if (with_zero) {
      m.node("DequantizeLinear", {"wq", "s", "z"}, {"wd"}, {attr_int("axis", 0)});
    } else {
      m.node("DequantizeLinear", {"wq", "s"}, {"wd"}, {attr_int("axis", 0)});
    }
    m.node("Conv", {"x", "wd"}, {"y"});
    m.output("y");
    const Graph graph = build(m);
    const TensorId id = find_tensor(graph, "wd").value_or(kNoTensor);
    REQUIRE(id != kNoTensor);
    REQUIRE(graph.tensors[id].kind == TensorKind::Constant);
    for (std::size_t k = 0; k < q.size(); ++k)
      CHECK(graph.tensors[id].value.f[k] == static_cast<float>(q[k]) * scale[k / 2]);
    // The recovered integers are the initializer's, the scale that of each channel.
    const auto found = recover_int8_weights(graph.tensors[id].value);
    REQUIRE(found);
    for (std::size_t k = 0; k < q.size(); ++k) {
      CHECK(static_cast<std::int8_t>(found->bytes[k]) * found->scale[k / 2] == graph.tensors[id].value.f[k]);
    }
  }
}

// A scale of shape [1] is a scalar, as the pair fusion reads it; it was refused as DequantizeLinear unknown.
TEST_CASE("int8: integer weights with a scale of shape [1] fold into q × scale", "[lower][int8]") {
  ModelBuilder m(19);
  m.input("x", {1, 2, 4, 4});
  const std::vector<int> q = {-128, 127, 5, -3, 0, 64};
  m.initializer(int8_values("wq", {3, 2, 1, 1}, q)).weight("s", {1}, {0.01F});
  m.node("DequantizeLinear", {"wq", "s"}, {"wd"}, {attr_int("axis", 0)});
  m.node("Conv", {"x", "wd"}, {"y"});
  m.output("y");
  const Graph graph = build(m);
  const TensorId id = find_tensor(graph, "wd").value_or(kNoTensor);
  REQUIRE(id != kNoTensor);
  REQUIRE(graph.tensors[id].kind == TensorKind::Constant);
  for (std::size_t k = 0; k < q.size(); ++k)
    CHECK(graph.tensors[id].value.f[k] == static_cast<float>(q[k]) * 0.01F);
}

// The DequantizeLinear's scale sets the output's type: a Q in float and a DQ in float16 are not one pair.
TEST_CASE("int8: a Q/DQ pair with two scale types is not fused", "[lower][int8]") {
  ModelBuilder m(19);
  m.input("x", {1, 1, 2, 4});
  // 0.125, exact in both types: the same values, two types.
  m.weight("s", {}, {0.125F}).initializer(tensor_f16("s16", {}, std::vector<float>{0.125F}));
  m.initializer(int8_zero("zq")).initializer(int8_zero("zd"));
  m.node("QuantizeLinear", {"x", "s", "zq"}, {"q"});
  m.node("DequantizeLinear", {"q", "s16", "zd"}, {"y"});
  m.output("y");
  auto graph = load_onnx(m.bytes());
  REQUIRE_FALSE(graph);
  CHECK(graph.error().code == kirari::RefusalCode::OperatorUnknown);
  CHECK(graph.error().detail == "QuantizeLinear");
}

TEST_CASE("int8: the FakeQuantInt8 nodes enter the Convs on the INT8 grid, without changing the computation",
          "[lower][int8]") {
  ModelBuilder m(19);
  m.input("x", {1, 4, 6, 6});
  m.weight("s1", {}, {0.02F}).weight("s2", {}, {0.05F});
  for (const char* z : {"z1", "z2", "z3", "z4"}) m.initializer(int8_zero(z));
  m.weight("w1", {4, 4, 3, 3}, sequence(4 * 4 * 3 * 3, -0.5F, 0.5F));
  m.weight("b1", {4}, {0.1F, -0.2F, 0.05F, 0.0F});
  m.node("QuantizeLinear", {"x", "s1", "z1"}, {"xq"});
  m.node("DequantizeLinear", {"xq", "s1", "z2"}, {"xd"});
  m.node("Conv", {"xd", "w1", "b1"}, {"t1"}, {attr_ints("pads", {1, 1, 1, 1})});
  m.node("QuantizeLinear", {"t1", "s2", "z3"}, {"t1q"});
  m.node("DequantizeLinear", {"t1q", "s2", "z4"}, {"y"});
  m.output("y");
  const Graph before = build(m);
  REQUIRE(count_ops(before, OpKind::FakeQuantInt8) == 2);
  Graph after = before;
  REQUIRE(optimize(after));
  CHECK(count_ops(after, OpKind::FakeQuantInt8) == 0);
  CHECK(first_conv(after).in_quant == 0.02F);
  CHECK(first_conv(after).out_quant == 0.05F);
  const std::vector<NamedValue> inputs{{"x", random_floats({1, 4, 6, 6}, 3, -3.0F, 3.0F)}};
  CHECK(max_abs_diff(execute1(before, inputs).f, execute1(after, inputs).f) == 0.0F);
}

TEST_CASE("int8: an FP8 model (FLOAT8E4M3FN zeros) is refused at read time", "[lower][int8]") {
  constexpr std::int32_t kFloat8E4M3Fn = 17;  // ONNX type the reader no longer takes
  ModelBuilder m(19);
  m.input("x", {1, 1, 2, 4});
  m.weight("s", {}, {0.5F});
  m.initializer(tensor_header("zq", kFloat8E4M3Fn, {}).bytes(9, std::string(1, '\0')));
  m.initializer(tensor_header("zd", kFloat8E4M3Fn, {}).bytes(9, std::string(1, '\0')));
  m.node("QuantizeLinear", {"x", "s", "zq"}, {"q"});
  m.node("DequantizeLinear", {"q", "s", "zd"}, {"y"});
  m.output("y");
  auto graph = load_onnx(m.bytes());
  REQUIRE_FALSE(graph);
  CHECK(graph.error().code == kirari::RefusalCode::OnnxUnsupported);
}

TEST_CASE("int8: the integers and scales of the weights are found", "[lower][int8]") {
  const Dims dims{3, 2, 3, 3};
  const std::vector<float> raw = sequence(count_of(dims), -2.0F, 2.0F, 9);
  const std::size_t per = raw.size() / 3;
  // Channel 0: amax / 127; channel 1: a per-tensor scale, its largest integer below 127; channel 2: the
  // largest absolute value is -128 × scale.
  for (const bool half : {false, true}) {
    Value w = floats(dims, raw);
    const std::vector<float> scales = {0.013F, 0.031F, 0.0077F};
    for (std::size_t k = 0; k < raw.size(); ++k) {
      const float s = scales[k / per];
      w.f[k] = round_to_int8(raw[k] / s) * s;
      if (half) w.f[k] = kirari::kernels::ref::round_to_half(w.f[k]);
    }
    w.f[2 * per] = -128.0F * scales[2];
    if (half) w.f[2 * per] = kirari::kernels::ref::round_to_half(w.f[2 * per]);
    const auto found = recover_int8_weights(w);
    REQUIRE(found);
    for (std::size_t k = 0; k < w.f.size(); ++k) {
      const float rebuilt =
          static_cast<float>(static_cast<std::int8_t>(found->bytes[k])) * found->scale[k / per];
      CHECK(std::fabs(rebuilt - w.f[k]) <= std::ldexp(std::fabs(w.f[k]), -10) + 0x1p-25F);
    }
    CHECK(static_cast<std::int8_t>(found->bytes[2 * per]) == -128);
  }
  // Arbitrary weights (off the grid) are not recovered, nor weights that are not of rank 4.
  CHECK_FALSE(recover_int8_weights(floats(dims, raw)));
  CHECK_FALSE(recover_int8_weights(floats({4}, {1.0F, 2.0F, 3.0F, 4.0F})));
  // A zero channel is recovered, with scale 1.
  const auto zeros = recover_int8_weights(floats({2, 1, 1, 1}, {0.0F, 0.0F}));
  REQUIRE(zeros);
  CHECK(zeros->scale[0] == 1.0F);
}
