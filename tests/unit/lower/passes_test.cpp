// Passes: the optimized graph returns the same outputs as the imported graph (interpreter, 1e-5), on a
// SPAN-like network and a RIFE-like network.
#include "lower/passes.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <numeric>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/ref/half.h"
#include "lower/describe.h"
#include "test_util.h"

using kirari::RefusalCode;
using namespace kirari::lower;
using kirari::kernels::ref::round_to_half;
using namespace kirari::lower::test;

namespace {

ProtoWriter scalar_i64(std::string_view name, std::int64_t value) {
  return tensor_i64(name, {}, std::vector<std::int64_t>{value});
}

// AnimeJaNai's SPAN "unshuffle" in miniature: dynamic pads to a multiple of 2 computed from Shape,
// pixel_unshuffle as Reshape/Transpose/Reshape, three 3x3 Convs (scale, bias, PRelu, residual, Relu),
// pixel_shuffle, crop.
ModelBuilder span_like() {
  ModelBuilder m(17);
  m.input("x", {1, 3, -1, -1})
      .initializer(scalar_i64("i2", 2))
      .initializer(scalar_i64("i3", 3))
      .initializer(scalar_i64("two", 2))
      .ints("axis0", {0})
      .ints("z6", {0, 0, 0, 0, 0, 0})
      .ints("c13", {1, 3})
      .ints("c112", {1, 12})
      .ints("two1", {2})
      .ints("starts", {0, 0})
      .ints("axes23", {2, 3});
  m.node("Shape", {"x"}, {"sx"})
      .node("Gather", {"sx", "i2"}, {"h"})
      .node("Gather", {"sx", "i3"}, {"w"})
      .node("Mod", {"h", "two"}, {"hm"})
      .node("Sub", {"two", "hm"}, {"hs"})
      .node("Mod", {"hs", "two"}, {"ph"})
      .node("Mod", {"w", "two"}, {"wm"})
      .node("Sub", {"two", "wm"}, {"ws"})
      .node("Mod", {"ws", "two"}, {"pw"})
      .node("Unsqueeze", {"ph", "axis0"}, {"ph1"})
      .node("Unsqueeze", {"pw", "axis0"}, {"pw1"})
      .node("Concat", {"z6", "ph1", "pw1"}, {"pads"}, {attr_int("axis", 0)})
      .node("Pad", {"x", "pads"}, {"xp"}, {attr_string("mode", "reflect")})
      .node("Shape", {"xp"}, {"sp"})
      .node("Gather", {"sp", "i2"}, {"hp"})
      .node("Gather", {"sp", "i3"}, {"wp"})
      .node("Div", {"hp", "two"}, {"hh"})
      .node("Div", {"wp", "two"}, {"wh"})
      .node("Unsqueeze", {"hh", "axis0"}, {"hh1"})
      .node("Unsqueeze", {"wh", "axis0"}, {"wh1"})
      .node("Concat", {"c13", "hh1", "two1", "wh1", "two1"}, {"s6"}, {attr_int("axis", 0)})
      .node("Reshape", {"xp", "s6"}, {"t6"})
      .node("Transpose", {"t6"}, {"tt"}, {attr_ints("perm", {0, 1, 3, 5, 2, 4})})
      .node("Concat", {"c112", "hh1", "wh1"}, {"s4"}, {attr_int("axis", 0)})
      .node("Reshape", {"tt", "s4"}, {"u"});
  m.weight("w1", {16, 12, 3, 3}, sequence(std::size_t{16} * 12 * 9, -0.2F, 0.2F, 1))
      .weight("b1", {16}, sequence(16, -0.1F, 0.1F, 2))
      .weight("s1", {1, 16, 1, 1}, sequence(16, 0.5F, 1.5F, 3))
      .weight("a1", {16, 1, 1}, sequence(16, -0.1F, 0.1F, 4))
      .weight("slope", {16, 1, 1}, sequence(16, 0.05F, 0.3F, 5))
      .weight("w2", {16, 16, 3, 3}, sequence(std::size_t{16} * 16 * 9, -0.1F, 0.1F, 6))
      .weight("b2", {16}, sequence(16, -0.1F, 0.1F, 7))
      .weight("w3", {12, 16, 3, 3}, sequence(std::size_t{12} * 16 * 9, -0.1F, 0.1F, 8))
      .weight("b3", {12}, sequence(12, -0.1F, 0.1F, 9));
  const ProtoWriter pad1 = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"u", "w1", "b1"}, {"c1"}, {pad1})
      .node("Mul", {"c1", "s1"}, {"c1s"})
      .node("Add", {"a1", "c1s"}, {"c1b"})  // constant first: Add commutes
      .node("PRelu", {"c1b", "slope"}, {"p1"})
      .node("Conv", {"p1", "w2", "b2"}, {"c2"}, {pad1})
      .node("Add", {"p1", "c2"}, {"r2"})
      .node("Relu", {"r2"}, {"a2"})
      .node("Conv", {"a2", "w3", "b3"}, {"c3"}, {pad1});
  m.node("Concat", {"c13", "two1", "two1", "hh1", "wh1"}, {"d6"}, {attr_int("axis", 0)})
      .node("Reshape", {"c3", "d6"}, {"dt"})
      .node("Transpose", {"dt"}, {"dtt"}, {attr_ints("perm", {0, 1, 4, 2, 5, 3})})
      .node("Mul", {"hh1", "two1"}, {"H1"})
      .node("Mul", {"wh1", "two1"}, {"W1"})
      .node("Concat", {"c13", "H1", "W1"}, {"o4"}, {attr_int("axis", 0)})
      .node("Reshape", {"dtt", "o4"}, {"o"})
      .node("Unsqueeze", {"h", "axis0"}, {"h1"})
      .node("Unsqueeze", {"w", "axis0"}, {"w1d"})
      .node("Concat", {"h1", "w1d"}, {"ends"}, {attr_int("axis", 0)})
      .node("Slice", {"o", "starts", "ends", "axes23"}, {"crop"})
      .node("Identity", {"crop"}, {"y"})
      .output("y");
  return m;
}

// RIFE-like frame synthesis: flow estimated at low resolution, upsampled, two GridSamples (border,
// align_corners), mask through ConvTranspose and Sigmoid.
ModelBuilder rife_like() {
  std::vector<float> base;
  for (int y = 0; y < 8; ++y) {
    for (int x = 0; x < 8; ++x) {
      base.push_back(-1.0F + (2.0F * static_cast<float>(x) / 7.0F));
      base.push_back(-1.0F + (2.0F * static_cast<float>(y) / 7.0F));
    }
  }
  const ProtoWriter pad1 = attr_ints("pads", {1, 1, 1, 1});
  const std::vector<std::int64_t> to_nhwc{0, 2, 3, 1};
  const ProtoWriter align = attr_int("align_corners", 1);
  const ProtoWriter border = attr_string("padding_mode", "border");
  ModelBuilder m(17);
  m.input("img0", {1, 3, 8, 8})
      .input("img1", {1, 3, 8, 8})
      .weight("base", {1, 8, 8, 2}, base)
      .weight("down", {4}, {1, 1, 0.5F, 0.5F})
      .weight("up", {4}, {1, 1, 2, 2})
      .weight("wf", {8, 6, 3, 3}, sequence(std::size_t{8} * 6 * 9, -0.3F, 0.3F, 11))
      .weight("bf", {8}, sequence(8, -0.1F, 0.1F, 12))
      .weight("wo", {4, 8, 3, 3}, sequence(std::size_t{4} * 8 * 9, -0.5F, 0.5F, 13))
      .weight("bo", {4}, sequence(4, -0.2F, 0.2F, 14))
      .weight("wm", {8, 1, 4, 4}, sequence(std::size_t{8} * 16, -0.5F, 0.5F, 15))
      .weight("k", {}, {2.0F / 7.0F})
      .weight("one", {}, {1})
      .ints("split", {2, 2});
  m.node("Concat", {"img0", "img1"}, {"cat"}, {attr_int("axis", 1)})
      .node("Resize", {"cat", "", "down"}, {"small"}, {attr_string("mode", "linear")})
      .node("Conv", {"small", "wf", "bf"}, {"f"}, {pad1})
      .node("LeakyRelu", {"f"}, {"fa"}, {attr_float("alpha", 0.2F)})
      .node("Conv", {"fa", "wo", "bo"}, {"flow_s"}, {pad1})
      .node("Resize", {"flow_s", "", "up"}, {"flow_u"}, {attr_string("mode", "linear")})
      .node("Mul", {"flow_u", "k"}, {"flow"})
      .node("Split", {"flow", "split"}, {"f0", "f1"}, {attr_int("axis", 1)})
      .node("Transpose", {"f0"}, {"g0t"}, {attr_ints("perm", to_nhwc)})
      .node("Add", {"base", "g0t"}, {"g0"})
      .node("Transpose", {"f1"}, {"g1t"}, {attr_ints("perm", to_nhwc)})
      .node("Add", {"base", "g1t"}, {"g1"})
      .node("GridSample", {"img0", "g0"}, {"w0"}, {align, border})
      .node("GridSample", {"img1", "g1"}, {"w1"}, {align, border})
      .node("ConvTranspose", {"fa", "wm"}, {"mu"}, {attr_ints("strides", {2, 2}), pad1})
      .node("Sigmoid", {"mu"}, {"mask"})
      .node("Mul", {"w0", "mask"}, {"a"})
      .node("Sub", {"one", "mask"}, {"inv"})
      .node("Mul", {"w1", "inv"}, {"b"})
      .node("Add", {"a", "b"}, {"out"})
      .output("out");
  return m;
}

const ConvAttrs& conv_attrs(const Node& node) {
  const auto* attrs = std::get_if<ConvAttrs>(&node.attrs);
  REQUIRE(attrs != nullptr);
  return *attrs;
}

// Optimizes a copy and compares the interpreter's outputs before and after.
PassStats check_preserved(const Graph& before, Graph& after, const std::vector<NamedValue>& inputs) {
  after = before;
  auto stats = optimize(after);
  if (!stats) FAIL("refusal " << kirari::name(stats.error().code) << ": " << stats.error().detail);
  const std::vector<NamedValue> expected = execute(before, inputs);
  const std::vector<NamedValue> got = execute(after, inputs);
  REQUIRE(got.size() == expected.size());
  for (std::size_t k = 0; k < got.size(); ++k) {
    CHECK(got[k].name == expected[k].name);
    REQUIRE(got[k].value.dims == expected[k].value.dims);
    CHECK(max_abs_diff(got[k].value.f, expected[k].value.f) < 1e-5F);
  }
  return *stats;
}

}  // namespace

TEST_CASE("passes: miniature SPAN with even dimensions, reduced to four nodes", "[lower][passes]") {
  const Graph before = build(span_like(), {{.name = "x", .dims = {1, 3, 6, 10}}});
  Graph after;
  const PassStats stats =
      check_preserved(before, after, {{.name = "x", .value = random_floats({1, 3, 6, 10}, 21)}});

  CHECK(stats.pixel_shuffles == 2);
  CHECK(stats.bias == 2);
  CHECK(stats.residuals == 1);
  CHECK(stats.activations == 2);
  CHECK(stats.identities >= 3);  // zero Pad, whole Slice, Identity
  CHECK(stats.spaces == 1);
  REQUIRE(after.nodes.size() == 4);
  CHECK(after.nodes[0].op == OpKind::SpaceToDepth);
  CHECK(std::get<BlockAttrs>(after.nodes[0].attrs).mode == BlockMode::Crd);
  CHECK(count_ops(after, OpKind::DepthToSpace) == 0);
  CHECK(count_ops(after, OpKind::Conv) == 3);

  const ConvAttrs& first = conv_attrs(after.nodes[1]);
  CHECK(first.epilogue.act == Activation::PRelu);
  CHECK_FALSE(first.epilogue.residual);
  const ConvAttrs& second = conv_attrs(after.nodes[2]);
  CHECK(second.epilogue.residual);
  CHECK(second.epilogue.act == Activation::Relu);
  const ConvAttrs& last = conv_attrs(after.nodes[3]);
  CHECK(last.epilogue.act == Activation::None);
  CHECK(last.epilogue.space == 2);  // the final DepthToSpace written by the last Conv
  CHECK(last.epilogue.space_mode == BlockMode::Crd);

  // The output keeps its name, the input and the output stay in Nchw.
  CHECK(after.tensors[after.outputs[0]].name == "y");
  CHECK(after.tensors[after.inputs[0]].layout == Layout::Nchw);
  CHECK(after.tensors[after.outputs[0]].layout == Layout::Nchw);
  CHECK(stats.nhwc == 3);
  const Tensor& unshuffled = after.tensors[after.nodes[0].outputs[0]];
  CHECK(unshuffled.layout == Layout::Nhwc16);
  CHECK(storage_bytes(unshuffled) == std::uint64_t{3} * 5 * 16 * 4);  // 12 channels stored on 16
}

TEST_CASE("passes: miniature SPAN with odd dimensions, pads and crop kept", "[lower][passes]") {
  const Graph before = build(span_like(), {{.name = "x", .dims = {1, 3, 5, 7}}});
  Graph after;
  const PassStats stats =
      check_preserved(before, after, {{.name = "x", .value = random_floats({1, 3, 5, 7}, 22)}});
  CHECK(stats.pixel_shuffles == 2);
  REQUIRE(after.nodes.size() == 6);
  CHECK(after.nodes[0].op == OpKind::Pad);
  CHECK(after.nodes[5].op == OpKind::Slice);
  CHECK(after.tensors[after.outputs[0]].dims == Dims{1, 3, 5, 7});
  CHECK(count_ops(after, OpKind::Shape) == 0);
  CHECK(count_ops(after, OpKind::Reshape) == 0);
}

TEST_CASE("passes: miniature RIFE, GridSample and ConvTranspose preserved", "[lower][passes]") {
  const Graph before = build(rife_like());
  Graph after;
  const PassStats stats = check_preserved(before, after,
                                          {{.name = "img0", .value = random_floats({1, 3, 8, 8}, 31, 0, 1)},
                                           {.name = "img1", .value = random_floats({1, 3, 8, 8}, 32, 0, 1)}});
  CHECK(stats.activations == 1);  // Conv + LeakyRelu; Sigmoid follows a ConvTranspose
  CHECK(count_ops(after, OpKind::GridSample) == 2);
  CHECK(count_ops(after, OpKind::LeakyRelu) == 0);
  CHECK(count_ops(after, OpKind::Sigmoid) == 1);
  // The [N, H, W, 2] grid has no channels: it stays in Nchw.
  for (const Node& node : after.nodes) {
    if (node.op == OpKind::GridSample) CHECK(after.tensors[node.inputs[1]].layout == Layout::Nchw);
  }
}

TEST_CASE("passes: F16 constants folded, type kept", "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {1, 2, 4, 4}, onnx::kFloat16)
      .initializer(tensor_f16("w", {4, 2, 3, 3}, sequence(72, -0.5F, 0.5F, 41)))
      .initializer(tensor_f16("s", {1, 4, 1, 1}, std::vector<float>{0.5F, 2, -1, 0.25F}))
      .node("Conv", {"x", "w"}, {"c"}, {attr_ints("pads", {1, 1, 1, 1})})
      .node("Mul", {"c", "s"}, {"m"})
      .node("Sigmoid", {"m"}, {"y"})
      .output("y");
  const Graph before = build(m);
  Graph after;
  std::vector<float> input = sequence(32, -1, 1, 42);
  for (float& v : input) v = round_to_half(v);
  const PassStats stats =
      check_preserved(before, after, {{.name = "x", .value = floats({1, 2, 4, 4}, input, DataType::F16)}});
  CHECK(stats.bias == 1);
  CHECK(stats.activations == 1);
  REQUIRE(after.nodes.size() == 1);
  CHECK(after.tensors[after.nodes[0].inputs[kConvW]].type == DataType::F16);
  CHECK(after.tensors[after.outputs[0]].type == DataType::F16);
}

// Weights of 1000 by 100 is 10^5, beyond float16: the Mul stays out of the Conv, whose outputs stay finite.
TEST_CASE("passes: a Mul whose fused weights would overflow float16 is not fused", "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {1, 2, 4, 4}, onnx::kFloat16)
      .initializer(tensor_f16("w", {4, 2, 3, 3}, std::vector<float>(72, 1000.0F)))
      .initializer(tensor_f16("s", {1, 4, 1, 1}, std::vector<float>{100, 100, 100, 100}))
      .node("Conv", {"x", "w"}, {"c"}, {attr_ints("pads", {1, 1, 1, 1})})
      .node("Mul", {"c", "s"}, {"y"})
      .output("y");
  const Graph before = build(m);
  Graph after;
  std::vector<float> input = sequence(32, -1e-3F, 1e-3F, 43);
  for (float& v : input) v = round_to_half(v);
  const PassStats stats =
      check_preserved(before, after, {{.name = "x", .value = floats({1, 2, 4, 4}, input, DataType::F16)}});
  CHECK(stats.bias == 0);
  CHECK(std::ranges::count(after.nodes, OpKind::Mul, &Node::op) == 1);
}

TEST_CASE("passes: Sub, Div, Clip and Tanh folded, residual followed by an activation", "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {1, 3, 5, 5})
      .weight("w1", {4, 3, 3, 3}, sequence(108, -0.4F, 0.4F, 51))
      .weight("w2", {4, 4, 1, 1}, sequence(16, -0.4F, 0.4F, 52))
      .weight("w3", {4, 4, 3, 3}, sequence(144, -0.4F, 0.4F, 53))
      .weight("sub", {4, 1, 1}, {0.1F, -0.2F, 0.3F, 0})
      .weight("div", {}, {0.5F})
      .weight("lo", {}, {-0.25F})
      .weight("hi", {}, {0.25F})
      .node("Conv", {"x", "w1"}, {"c1"}, {attr_ints("pads", {1, 1, 1, 1})})
      .node("Sub", {"c1", "sub"}, {"s1"})
      .node("Div", {"s1", "div"}, {"d1"})
      .node("Clip", {"d1", "lo", "hi"}, {"k1"})
      .node("Conv", {"k1", "w2"}, {"c2"})
      .node("Add", {"c2", "k1"}, {"r2"})
      .node("Tanh", {"r2"}, {"t2"})
      .node("Conv", {"t2", "w3"}, {"c3"}, {attr_ints("pads", {1, 1, 1, 1})})
      .node("Sub", {"sub", "c3"}, {"y"})  // constant on the left of a Sub: not commutative, kept
      .output("y");
  const Graph before = build(m);
  Graph after;
  const PassStats stats =
      check_preserved(before, after, {{.name = "x", .value = random_floats({1, 3, 5, 5}, 54)}});
  CHECK(stats.bias == 2);
  CHECK(stats.residuals == 1);
  CHECK(stats.activations == 2);
  REQUIRE(after.nodes.size() == 4);
  CHECK(conv_attrs(after.nodes[0]).epilogue.act == Activation::Clip);
  CHECK(conv_attrs(after.nodes[0]).epilogue.hi == 0.25F);
  CHECK(conv_attrs(after.nodes[1]).epilogue.residual);
  CHECK(conv_attrs(after.nodes[1]).epilogue.act == Activation::Tanh);
  CHECK(after.nodes[3].op == OpKind::Sub);
  const std::string text = describe_nodes(after);
  CHECK(text.find("k3x3 s1x1 g1 +bias +Clip") != std::string::npos);
  CHECK(text.find("+residual +Tanh") != std::string::npos);
}

namespace {

// What sets a graph apart from Relu(c) − slope × Relu(−c) with one slope, the five nodes GMFSS's graphs write
// for a PReLU. The last six only look like them.
enum class FiveNodes : std::uint8_t {
  SlopeFirst,
  SlopeSecond,
  SlopePerChannel,
  SlopeRead,    // an input of the graph
  OtherTensor,  // −d, not −c
  SameSign,     // Relu(c) twice
  Reversed,     // slope × Relu(−c) − Relu(c)
  Added,
};

// The five nodes between two Convs.
ModelBuilder five_nodes(FiveNodes variant) {
  using Names = std::initializer_list<std::string_view>;
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  ModelBuilder m;
  m.input("x", {1, 3, 5, 5})
      .weight("w1", {4, 3, 3, 3}, sequence(108, -0.4F, 0.4F, 71))
      .weight("w2", {4, 4, 3, 3}, sequence(144, -0.4F, 0.4F, 72));
  if (variant == FiveNodes::SlopeRead) {
    m.input("slope", {1, 1, 1, 1});
  } else if (variant == FiveNodes::SlopePerChannel) {
    m.weight("slope", {4, 1, 1}, {0.1F, 0.2F, 0.3F, 0.4F});
  } else {
    m.weight("slope", {1, 1, 1, 1}, {0.25F});
  }
  m.node("Conv", {"x", "w1"}, {"c"}, {same})
      .node("Tanh", {"c"}, {"d"})
      .node("Relu", {"c"}, {"positive"})
      .node("Neg", {variant == FiveNodes::OtherTensor ? "d" : "c"}, {"opposite"})
      .node("Relu", {variant == FiveNodes::SameSign ? "c" : "opposite"}, {"negative"})
      .node("Mul",
            variant == FiveNodes::SlopeSecond ? Names{"negative", "slope"} : Names{"slope", "negative"},
            {"scaled"})
      .node(variant == FiveNodes::Added ? "Add" : "Sub",
            variant == FiveNodes::Reversed ? Names{"scaled", "positive"} : Names{"positive", "scaled"}, {"p"})
      .node("Conv", {"p", "w2"}, {"y"}, {same})
      .output("y");
  return m;
}

}  // namespace

TEST_CASE("passes: a LeakyRelu written as five nodes enters its Conv", "[lower][passes]") {
  const std::vector<NamedValue> inputs{{.name = "x", .value = random_floats({1, 3, 5, 5}, 73)}};
  for (const FiveNodes variant : {FiveNodes::SlopeFirst, FiveNodes::SlopeSecond}) {
    Graph after;
    const PassStats stats = check_preserved(build(five_nodes(variant)), after, inputs);
    CHECK(stats.leaky_relus == 1);
    REQUIRE(after.nodes.size() == 2);
    CHECK(conv_attrs(after.nodes[0]).epilogue.act == Activation::LeakyRelu);
    CHECK(conv_attrs(after.nodes[0]).epilogue.alpha == 0.25F);
  }
}

TEST_CASE("passes: what only looks like a LeakyRelu of five nodes stays", "[lower][passes]") {
  for (const FiveNodes variant : {FiveNodes::SlopePerChannel, FiveNodes::SlopeRead, FiveNodes::OtherTensor,
                                  FiveNodes::SameSign, FiveNodes::Reversed, FiveNodes::Added}) {
    INFO("variant " << static_cast<int>(variant));
    std::vector<NamedValue> inputs{{.name = "x", .value = random_floats({1, 3, 5, 5}, 74)}};
    if (variant == FiveNodes::SlopeRead)
      inputs.push_back({.name = "slope", .value = floats({1, 1, 1, 1}, {0.3F})});
    Graph after;
    CHECK(check_preserved(build(five_nodes(variant)), after, inputs).leaky_relus == 0);
    CHECK(std::ranges::none_of(after.nodes, [](const Node& n) { return n.op == OpKind::LeakyRelu; }));
  }
  // The slope's shape gives the output an axis that c does not have.
  ModelBuilder m;
  m.input("c", {4, 5, 5})
      .weight("slope", {1, 1, 1, 1}, {0.25F})
      .node("Relu", {"c"}, {"positive"})
      .node("Neg", {"c"}, {"opposite"})
      .node("Relu", {"opposite"}, {"negative"})
      .node("Mul", {"slope", "negative"}, {"scaled"})
      .node("Sub", {"positive", "scaled"}, {"y"})
      .output("y");
  Graph after;
  CHECK(
      check_preserved(build(m), after, {{.name = "c", .value = random_floats({4, 5, 5}, 75)}}).leaky_relus ==
      0);
}

// GMFSS's fusion gives one tensor to several PReLUs: their graph has one Relu(c) and one Relu(−c) for all.
TEST_CASE("passes: LeakyRelus of five nodes that share their Relus", "[lower][passes]") {
  ModelBuilder m;
  m.input("c", {1, 4, 5, 5})
      .weight("s1", {1, 1, 1, 1}, {0.25F})
      .weight("s2", {1, 1, 1, 1}, {-0.5F})
      .node("Relu", {"c"}, {"positive"})
      .node("Neg", {"c"}, {"opposite"})
      .node("Relu", {"opposite"}, {"negative"})
      .node("Mul", {"s1", "negative"}, {"m1"})
      .node("Sub", {"positive", "m1"}, {"y1"})
      .node("Mul", {"s2", "negative"}, {"m2"})
      .node("Sub", {"positive", "m2"}, {"y2"})
      .output("y1")
      .output("y2");
  Graph after;
  const PassStats stats =
      check_preserved(build(m), after, {{.name = "c", .value = random_floats({1, 4, 5, 5}, 76)}});
  CHECK(stats.leaky_relus == 2);
  REQUIRE(after.nodes.size() == 2);
  for (const Node& node : after.nodes) CHECK(node.op == OpKind::LeakyRelu);
}

namespace {

// Who reads the LeakyRelu of a block that activates before it convolves, besides its two Convs.
enum class BlockReader : std::uint8_t {
  Nobody,
  Sigmoid,
  Residual,  // of one of the Convs
  Caller,    // an output of the graph
};

// f = Conv(x), a = LeakyRelu(f), y = f + Conv(a), z = Conv(a): GMFSS's GridNet, feature and metric networks.
ModelBuilder activated_first(BlockReader other, float slope = 0.25F) {
  ModelBuilder m;
  m.input("x", {1, 3, 6, 5})
      .weight("w0", {4, 3, 3, 3}, sequence(108, -0.4F, 0.4F, 81))
      .weight("w1", {4, 4, 3, 3}, sequence(144, -0.4F, 0.4F, 82))
      .weight("w2", {2, 4, 1, 1}, sequence(8, -0.4F, 0.4F, 83))
      .node("Conv", {"x", "w0"}, {"f"}, {attr_ints("pads", {1, 1, 1, 1})})
      .node("LeakyRelu", {"f"}, {"a"}, {attr_float("alpha", slope)})
      .node("Conv", {"a", "w1"}, {"c1"}, {attr_ints("pads", {1, 1, 1, 1})})
      .node("Add", {"c1", other == BlockReader::Residual ? "a" : "f"}, {"y"})
      .node("Conv", {"a", "w2"}, {"z"})
      .output("y")
      .output("z");
  if (other == BlockReader::Sigmoid) m.node("Sigmoid", {"a"}, {"s"}).output("s");
  if (other == BlockReader::Residual) m.node("Sigmoid", {"f"}, {"s"}).output("s");
  if (other == BlockReader::Caller) m.output("a");
  return m;
}

}  // namespace

TEST_CASE("passes: the LeakyRelu of a block that activates first enters the Convs that read it",
          "[lower][passes]") {
  const std::vector<NamedValue> x{{.name = "x", .value = random_floats({1, 3, 6, 5}, 84)}};
  Graph after;
  CHECK(check_preserved(build(activated_first(BlockReader::Nobody)), after, x).input_activations == 1);
  CHECK(count_ops(after, OpKind::LeakyRelu) == 0);
  const TensorId source = after.nodes.front().outputs[0];
  int activated = 0;
  for (const Node& node : after.nodes) {
    if (node.op != OpKind::Conv || conv_attrs(node).in_slope == 1.0F) continue;
    ++activated;
    CHECK(conv_attrs(node).in_slope == 0.25F);
    CHECK(node.inputs[kConvX] == source);
  }
  CHECK(activated == 2);
  CHECK(describe_nodes(after).contains("LeakyRelu 0.25 of the input +residual"));

  for (const BlockReader other : {BlockReader::Sigmoid, BlockReader::Residual, BlockReader::Caller}) {
    INFO("reader " << static_cast<int>(other));
    CHECK(check_preserved(build(activated_first(other)), after, x).input_activations == 0);
    CHECK(count_ops(after, OpKind::LeakyRelu) == 1);
  }
  // The kernels take the larger of v and slope × v, which holds up to a slope of 1.
  CHECK(check_preserved(build(activated_first(BlockReader::Nobody, -0.25F)), after, x).input_activations ==
        1);
  CHECK(check_preserved(build(activated_first(BlockReader::Nobody, 1.5F)), after, x).input_activations == 0);
}

TEST_CASE("passes: a wide image that the caller holds in planes keeps its activation", "[lower][passes]") {
  const auto fused = [](std::int64_t channels, OptimizeOptions options) {
    ModelBuilder m;
    m.input("x", {1, channels, 6, 5})
        .weight("w1", {channels, channels, 1, 1},
                sequence(static_cast<std::size_t>(channels * channels), -0.4F, 0.4F, 85))
        .weight("w2", {16, channels, 1, 1},
                sequence(static_cast<std::size_t>(16 * channels), -0.4F, 0.4F, 86))
        .node("LeakyRelu", {"x"}, {"a"}, {attr_float("alpha", 0.25F)})
        .node("Conv", {"a", "w1"}, {"f"})
        .node("LeakyRelu", {"f"}, {"b"}, {attr_float("alpha", 0.5F)})
        .node("Conv", {"b", "w2"}, {"y"})
        .output("f")
        .output("y");
    Graph graph = build(m);
    const auto report = optimize(graph, options);
    REQUIRE(report);
    return report->input_activations;
  };
  CHECK(fused(7, {}) == 2);
  CHECK(fused(8, {}) == 0);
  CHECK(fused(8, {.input_nhwc_external = true}) == 1);
  CHECK(fused(8, {.input_nhwc_min_channels = 9, .input_nhwc_external = true}) == 0);
  CHECK(fused(8, {.output_nhwc_external = true}) == 1);
  CHECK(fused(8, {.input_nhwc_external = true, .output_nhwc_external = true}) == 2);
}

namespace {

enum class LumaTail : std::uint8_t { Wrapped, NearestColor, ColorReversed };

// The wrapper of tools/upscale/wrap_luma_rgb.py around a miniature luma network (a 3 × 3 Conv to four phases,
// DepthToSpace ×2, Clip); variant breaks the pattern at one place.
ModelBuilder luma_rgb(LumaTail variant) {
  ModelBuilder m;
  m.input("rgb", {1, 3, 5, 7})
      .weight("luma_weights", {1, 3, 1, 1}, {0.2126F, 0.7152F, 0.0722F})
      .weight("scales", {4}, {1, 1, 2, 2})
      .weight("zero", {}, {0.0F})
      .weight("one", {}, {1.0F})
      .weight("w", {4, 1, 3, 3}, sequence(36, -0.5F, 0.5F, 61))
      .weight("b", {4}, {0.1F, -0.1F, 0.2F, 0.0F})
      .node("Conv", {"rgb", "luma_weights"}, {"y"})
      .node("Concat", {"y", "y", "y"}, {"y3"}, {attr_int("axis", 1)})
      .node("Sub",
            variant == LumaTail::ColorReversed ? std::initializer_list<std::string_view>{"y3", "rgb"}
                                               : std::initializer_list<std::string_view>{"rgb", "y3"},
            {"chroma"})
      .node("Resize", {"chroma", "", "scales"}, {"chroma_up"},
            {attr_string("mode", variant == LumaTail::NearestColor ? "nearest" : "linear"),
             attr_string("coordinate_transformation_mode", "half_pixel")})
      .node("Conv", {"y", "w", "b"}, {"phases"}, {attr_ints("pads", {1, 1, 1, 1})})
      .node("DepthToSpace", {"phases"}, {"luma_up"}, {attr_int("blocksize", 2)})
      .node("Clip", {"luma_up", "zero", "one"}, {"luma_out"})
      .node("Concat", {"luma_out", "luma_out", "luma_out"}, {"y_up3"}, {attr_int("axis", 1)})
      .node("Add", {"chroma_up", "y_up3"}, {"rgb_up"})
      .node("Clip", {"rgb_up", "zero", "one"}, {"out"})
      .output("out");
  return m;
}

}  // namespace

TEST_CASE("passes: end of a luma model wrapped in RGB folded into LumaChroma", "[lower][passes]") {
  const Graph before = build(luma_rgb(LumaTail::Wrapped));
  Graph after;
  const PassStats stats =
      check_preserved(before, after, {{.name = "rgb", .value = random_floats({1, 3, 5, 7}, 62, 0, 1)}});
  CHECK(stats.luma_chroma == 1);
  // Y''s Conv stays for the network, the phases' Conv writes the upscaled luma; everything else is fused.
  REQUIRE(after.nodes.size() == 3);
  CHECK(count_ops(after, OpKind::Conv) == 2);
  CHECK(count_ops(after, OpKind::Clip) == 0);
  CHECK(count_ops(after, OpKind::Concat) == 0);
  const Node& tail = after.nodes[2];
  REQUIRE(tail.op == OpKind::LumaChroma);
  const auto& attrs = std::get<LumaChromaAttrs>(tail.attrs);
  CHECK(attrs.luma == std::array{0.2126F, 0.7152F, 0.0722F});
  CHECK(attrs.lo == 0.0F);
  CHECK(attrs.hi == 1.0F);
  CHECK(attrs.out_lo == 0.0F);
  CHECK(attrs.out_hi == 1.0F);
  CHECK(tail.inputs[0] == after.inputs[0]);
  CHECK(after.tensors[tail.inputs[1]].dims == Dims{1, 1, 10, 14});
  CHECK(after.tensors[after.outputs[0]].name == "out");
}

TEST_CASE("passes: a nearest or inverted color is not the end of a luma model", "[lower][passes]") {
  for (const LumaTail variant : {LumaTail::NearestColor, LumaTail::ColorReversed}) {
    INFO(static_cast<int>(variant));
    const Graph before = build(luma_rgb(variant));
    Graph after;
    const PassStats stats =
        check_preserved(before, after, {{.name = "rgb", .value = random_floats({1, 3, 5, 7}, 63, 0, 1)}});
    CHECK(stats.luma_chroma == 0);
    CHECK(count_ops(after, OpKind::LumaChroma) == 0);
    CHECK(count_ops(after, OpKind::Resize) == 1);
  }
}

TEST_CASE("passes: dead code, no-op node between input and output", "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {2, 3}).node("Relu", {"x"}, {"y"}).node("Tanh", {"x"}, {"dead"}).output("y");
  Graph graph = build(m);
  CHECK(eliminate_dead_code(graph) == 1);
  CHECK(graph.nodes.size() == 1);
  CHECK_FALSE(find_tensor(graph, "dead"));

  // Identity from an input to an output: nothing can write the output in its place.
  ModelBuilder copy;
  copy.input("x", {2}).node("Identity", {"x"}, {"y"}).output("y");
  Graph kept = build(copy);
  REQUIRE(optimize(kept));
  CHECK(kept.nodes.size() == 1);
  CHECK(execute1(kept, {{.name = "x", .value = floats({2}, {1, 2})}}).f == std::vector<float>{1, 2});
}

TEST_CASE("passes: a long chain of no-op nodes disappears in linear time", "[lower][passes]") {
  // One removal per node over 100,000 nodes: rereading the graph each time made ten billion visits.
  constexpr int kCount = 100'000;
  ModelBuilder m;
  m.input("t0", {3});
  for (int n = 1; n <= kCount; ++n) m.node("Identity", {std::format("t{}", n - 1)}, {std::format("t{}", n)});
  m.node("Relu", {std::format("t{}", kCount)}, {"r"}).node("Identity", {"r"}, {"y"});
  m.node("Sigmoid", {"r"}, {"z"}).output("y").output("z");
  Graph graph = build(m);
  const auto started = std::chrono::steady_clock::now();
  const auto stats = optimize(graph);
  const auto spent = std::chrono::steady_clock::now() - started;
  REQUIRE(stats);
  CHECK(stats->identities == kCount + 1);
  REQUIRE(graph.nodes.size() == 2);
  // The Relu writes the graph output, which its other reader now reads.
  CHECK(graph.tensors[graph.nodes[0].inputs[0]].name == "t0");
  CHECK(graph.tensors[graph.nodes[0].outputs[0]].name == "y");
  CHECK(graph.tensors[graph.nodes[1].inputs[0]].name == "y");
  INFO("passes: " << std::chrono::duration_cast<std::chrono::milliseconds>(spent).count() << " ms");
  CHECK(spent < std::chrono::seconds(10));
}

TEST_CASE("passes: a graph of too many nodes is refused before the fusions", "[lower][passes]") {
  ModelBuilder m;
  m.input("t0", {3});
  constexpr int kCount = 20'000;
  for (int n = 1; n <= kCount; ++n) m.node("Relu", {std::format("t{}", n - 1)}, {std::format("t{}", n)});
  m.output(std::format("t{}", kCount));
  Graph graph = build(m);
  const auto stats = optimize(graph);
  REQUIRE_FALSE(stats);
  CHECK(stats.error().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("passes: a fully constant graph folds", "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {3})
      .weight("a", {3}, {1, 2, 3})
      .weight("b", {3}, {4, 5, 6})
      .node("Mul", {"a", "b"}, {"ab"})
      .node("Add", {"x", "ab"}, {"y"})
      .output("y");
  Graph graph = build(m);
  auto stats = optimize(graph);
  REQUIRE(stats);
  CHECK(stats->folded == 1);
  REQUIRE(graph.nodes.size() == 1);
  CHECK(graph.tensors[graph.nodes[0].inputs[1]].value.f == std::vector<float>{4, 10, 18});
}

TEST_CASE("passes: a chain of constant nodes written twice is computed once", "[lower][passes]") {
  // GMFlow's window mask: each attention layer expands it to its own shape, then repeats it for its images,
  // with shapes of its own. Beyond the folding's size, so the nodes stay.
  ModelBuilder m;
  m.input("x", {1, 1, 1000})
      .weight("rows", {1, 1200, 1}, sequence(1200, -1, 1, 1))
      .weight("columns", {1, 1, 1000}, sequence(1000, -1, 1, 2))
      .ints("windows", {4, 1200, 1000})
      .node("Sub", {"rows", "columns"}, {"offsets"})
      .node("Expand", {"offsets", "windows"}, {"mask"});
  std::string sum = "x";
  for (const std::string layer : {"1", "3"}) {
    m.ints("shape" + layer, {4, 1200, 1000}).ints("repeats" + layer, {2, 1, 1});
    m.node("Expand", {"mask", "shape" + layer}, {"same" + layer});
    m.node("Tile", {"same" + layer, "repeats" + layer}, {"tiled" + layer});
    m.node("Add", {sum, "tiled" + layer}, {"sum" + layer});
    sum = "sum" + layer;
  }
  m.node("Relu", {sum}, {"y"}).output("y");
  const Graph before = build(m);
  Graph after = before;
  REQUIRE(optimize(after));
  CHECK(count_ops(after, OpKind::Expand) == 1);
  CHECK(count_ops(after, OpKind::Tile) == 1);
  CHECK(count_ops(after, OpKind::Add) == 2);
  CHECK(constant_nodes_first(after) == 2);
  const std::vector<NamedValue> inputs{{.name = "x", .value = random_floats({1, 1, 1000}, 3)}};
  CHECK(execute1(after, inputs).f == execute1(before, inputs).f);
}

TEST_CASE("passes: folding stops at its budget, and nothing is folded for nobody", "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {100}).ints("shape", {100});
  std::string sum = "x";
  for (int k = 0; k < 5; ++k) {
    const std::string n = std::to_string(k);
    m.weight("w" + n, {1}, {static_cast<float>(k)}).node("Expand", {"w" + n, "shape"}, {"c" + n});
    m.node("Add", {sum, "c" + n}, {"s" + n});
    m.node("Expand", {"w" + n, "shape"}, {"dead" + n});
    sum = "s" + n;
  }
  m.node("Relu", {sum}, {"y"}).output("y");
  const Graph before = build(m);
  Graph graph = before;
  CHECK(eliminate_dead_code(graph) == 5);
  // Two values of 100 floats fit, the three others stay computed at run time, with the same result.
  const auto folded = fold_constants(graph, 999);
  REQUIRE(folded);
  CHECK(*folded == 2);
  CHECK(count_ops(graph, OpKind::Expand) == 3);
  const std::vector<NamedValue> inputs{{.name = "x", .value = random_floats({100}, 7)}};
  CHECK(execute1(graph, inputs).f == execute1(before, inputs).f);

  // The dead nodes leave before the folding, which does not spend its budget on them.
  Graph whole = before;
  const auto stats = optimize(whole);
  REQUIRE(stats);
  CHECK(stats->dead == 5);
  CHECK(stats->folded == 5);
}

// The bound held for each node: a chain of constant products, each under it, froze the loading.
TEST_CASE("passes: the work of a folding is bounded for the whole graph", "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {4, 4});
  m.weight("c0", {4, 4}, std::vector<float>(16, 0.25F)).weight("w", {4, 4}, std::vector<float>(16, 0.5F));
  for (int k = 0; k < 5; ++k) m.node("MatMul", {"c" + std::to_string(k), "w"}, {"c" + std::to_string(k + 1)});
  m.node("Add", {"x", "c5"}, {"y"}).output("y");
  const Graph before = build(m);
  Graph graph = before;
  // 16 values out, 16 in: two products fit in 600, the three others stay computed at run time.
  const auto folded = fold_constants(graph, kMaxFoldedBytes, 600);
  REQUIRE(folded);
  CHECK(*folded == 2);
  CHECK(count_ops(graph, OpKind::MatMul) == 3);
  const std::vector<NamedValue> inputs{{.name = "x", .value = random_floats({4, 4}, 11)}};
  CHECK(execute1(graph, inputs).f == execute1(before, inputs).f);
}

TEST_CASE("passes: constants of the same bits are one tensor", "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {3})
      .weight("a", {3}, {0, 1, 2})
      .weight("b", {3}, {0, 1, 2})
      .weight("c", {3}, {-0.0F, 1, 2})
      .weight("d", {1, 3}, {0, 1, 2})
      .node("Mul", {"x", "a"}, {"xa"})
      .node("Mul", {"xa", "b"}, {"xb"})
      .node("Mul", {"xb", "c"}, {"xc"})
      .node("Mul", {"xc", "d"}, {"y"})
      .output("y");
  Graph graph = build(m);
  const Graph before = graph;
  CHECK(merge_constants(graph) == 1);
  CHECK(graph.nodes[0].inputs[1] == graph.nodes[1].inputs[1]);
  CHECK(graph.nodes[2].inputs[1] != graph.nodes[1].inputs[1]);  // -0 is not 0
  CHECK(graph.nodes[3].inputs[1] != graph.nodes[1].inputs[1]);  // nor [1, 3] the shape [3]
  CHECK(std::ranges::count(graph.tensors, TensorKind::Constant, &Tensor::kind) == 3);
  const std::vector<NamedValue> inputs{{.name = "x", .value = random_floats({3}, 5)}};
  CHECK(execute1(graph, inputs).f == execute1(before, inputs).f);
  CHECK(merge_constants(graph) == 0);
}

TEST_CASE("passes: optimize requires inferred shapes", "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {1, -1}).node("Relu", {"x"}, {"y"}).output("y");
  auto graph = load_onnx(m.bytes());
  REQUIRE(graph);
  CHECK(optimize(*graph).error().code == RefusalCode::ShapeInvalid);
}

TEST_CASE("passes: an F16 to F16 Cast rounds, it stays", "[lower][passes]") {
  // The sum of two F16 is computed in FP32: only the Cast brings it back to the F16 grid.
  const ProtoWriter to_half = attr_int("to", onnx::kFloat16);
  ModelBuilder m;
  m.input("x", {1, 4})
      .input("z", {1, 4})
      .node("Cast", {"x"}, {"xh"}, {to_half})
      .node("Cast", {"z"}, {"zh"}, {to_half})
      .node("Add", {"xh", "zh"}, {"s"})
      .node("Cast", {"s"}, {"sh"}, {to_half})
      .node("Cast", {"sh"}, {"y"}, {attr_int("to", onnx::kFloat)})
      .output("y");
  const std::vector<float> xs{1.0F, 1.0F, 2.0F, 0.5F};
  const std::vector<float> zs{0.0003F, 0.0006F, 0.001F, 0.0001F};
  const std::vector<NamedValue> inputs{{.name = "x", .value = floats({1, 4}, xs)},
                                       {.name = "z", .value = floats({1, 4}, zs)}};
  const Graph before = build(m);
  Graph after;
  check_preserved(before, after, inputs);
  CHECK(count_ops(after, OpKind::Cast) == 4);
  const Value y = execute1(after, inputs);
  for (std::size_t k = 0; k < xs.size(); ++k) {
    const float sum = round_to_half(xs[k]) + round_to_half(zs[k]);
    CHECK(y.f[k] == round_to_half(sum));
  }
  CHECK(y.f[0] != round_to_half(xs[0]) + round_to_half(zs[0]));  // the rounding did happen
}

TEST_CASE("passes: Casts that typed kernels do themselves removed", "[lower][passes]") {
  // The pattern of an FP16 model that keeps Resize in float: the Resize reads the float16 source and writes
  // float16. The Cast that the Conv also reads stays: it keeps the given precision.
  ModelBuilder m;
  m.input("x", {1, 2, 4, 4}, onnx::kFloat16)
      .weight("scales", {4}, {1.0F, 1.0F, 2.0F, 2.0F})
      .weight("w", {2, 2, 1, 1}, {1.0F, 0.5F, -0.5F, 1.0F})
      .node("Cast", {"x"}, {"a"}, {attr_int("to", onnx::kFloat)})
      .node("Resize", {"a", "", "scales"}, {"r"}, {attr_string("mode", "linear")})
      .node("Cast", {"r"}, {"rh"}, {attr_int("to", onnx::kFloat16)})
      .node("Relu", {"rh"}, {"y"})
      .node("Conv", {"a", "w"}, {"c"})
      .output("y", onnx::kFloat16)
      .output("c");
  const Graph before = build(m);
  Graph after = before;
  REQUIRE(optimize(after));
  CHECK(fold_float_casts(after) == 1);
  CHECK(count_ops(after, OpKind::Cast) == 1);
  REQUIRE(validate(after));
  const auto resize = std::ranges::find(after.nodes, OpKind::Resize, &Node::op);
  REQUIRE(resize != after.nodes.end());
  CHECK(after.tensors[resize->inputs[0]].type == DataType::F16);
  CHECK(after.tensors[resize->outputs[0]].type == DataType::F16);

  Value x = random_floats({1, 2, 4, 4}, 3);
  x.type = DataType::F16;
  for (float& v : x.f) v = round_to_half(v);
  const std::vector<NamedValue> inputs{{.name = "x", .value = x}};
  auto want = run(before, inputs);
  auto got = run(after, inputs);
  REQUIRE(want);
  REQUIRE(got);
  REQUIRE(got->size() == want->size());
  for (std::size_t k = 0; k < got->size(); ++k) {
    const std::vector<float>& g = (*got)[k].value.f;
    const std::vector<float>& w = (*want)[k].value.f;
    REQUIRE(g.size() == w.size());
    // The interpreter only rounds at Casts: at most half a float16 step of difference.
    for (std::size_t i = 0; i < g.size(); ++i)
      CHECK(std::fabs(g[i] - w[i]) <= 1e-3F * (1.0F + std::fabs(w[i])));
  }
}

TEST_CASE("passes: Cast between equal types and to a graph output", "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {1, 4})
      .node("Sigmoid", {"x"}, {"s"})
      .node("Cast", {"s"}, {"t"}, {attr_int("to", onnx::kFloat)})
      .node("Cast", {"t"}, {"y"}, {attr_int("to", onnx::kFloat16)})
      .output("y", onnx::kFloat16);
  Graph graph = build(m);
  CHECK(fold_float_casts(graph) == 2);  // the Sigmoid writes the output directly, in float16
  REQUIRE(validate(graph));
  REQUIRE(graph.nodes.size() == 1);
  CHECK(graph.tensors[graph.nodes[0].outputs[0]].name == "y");
  CHECK(graph.tensors[graph.nodes[0].outputs[0]].type == DataType::F16);
}

// A flow (2 channels), an image (3), a mask (1) stay in Nchw: stored in groups of 16, they would read 5 to 16
// times their bytes. Activations of 8 channels and more move to Nhwc16.
TEST_CASE("passes: tensors with fewer than 8 channels stay in Nchw", "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {1, 3, 6, 6});
  m.weight("w8", {8, 3, 3, 3}, std::vector<float>(8 * 3 * 9, 0.1F));
  m.weight("w2", {2, 8, 3, 3}, std::vector<float>(2 * 8 * 9, 0.1F));
  m.weight("w1", {1, 2, 1, 1}, std::vector<float>(2, 0.5F));
  m.node("Conv", {"x", "w8"}, {"wide"}, {attr_ints("pads", {1, 1, 1, 1})});
  m.node("Relu", {"wide"}, {"wide_r"});
  m.node("Conv", {"wide_r", "w2"}, {"flow"}, {attr_ints("pads", {1, 1, 1, 1})});
  m.node("Tanh", {"flow"}, {"flow_t"});
  m.node("Conv", {"flow_t", "w1"}, {"mask"});
  m.node("Sigmoid", {"mask"}, {"y"}).output("y");
  Graph graph = build(m);
  REQUIRE(optimize(graph));
  for (const Tensor& t : graph.tensors) {
    if (t.kind != TensorKind::Activation || t.dims.size() != 4 ||
        is_graph_output(graph, find_tensor(graph, t.name).value()))
      continue;
    INFO(t.name << ": " << t.dims[1] << " channels");
    CHECK(t.layout == (t.dims[1] >= 8 ? Layout::Nhwc16 : Layout::Nchw));
  }
  CHECK(std::ranges::any_of(graph.tensors, [](const Tensor& t) { return t.layout == Layout::Nhwc16; }));
}

// Fusions share an index of readers and producers, rebuilt only after each fusion: a long Conv + Relu chain
// fuses entirely, each Relu into its Conv.
TEST_CASE("passes: a long Conv + Relu chain fuses without losing anything", "[lower][passes]") {
  constexpr int kLayers = 400;
  ModelBuilder m;
  m.input("x", {1, 4, 6, 6});
  m.weight("w", {4, 4, 3, 3}, std::vector<float>(4 * 4 * 9, 0.01F));
  std::string previous = "x";
  for (int k = 0; k < kLayers; ++k) {
    const std::string conv = "c" + std::to_string(k);
    const std::string relu = "r" + std::to_string(k);
    m.node("Conv", {previous, "w"}, {conv}, {attr_ints("pads", {1, 1, 1, 1})});
    m.node("Relu", {conv}, {relu});
    previous = relu;
  }
  m.node("Relu", {previous}, {"y"}).output("y");
  Graph graph = build(m);
  REQUIRE(graph.nodes.size() == static_cast<std::size_t>((2 * kLayers) + 1));
  const auto stats = optimize(graph);
  REQUIRE(stats);
  // One Conv per layer, each with its Relu; the final Relu finds no free Conv anymore and stays alone.
  CHECK(graph.nodes.size() == static_cast<std::size_t>(kLayers + 1));
  CHECK(std::ranges::count(graph.nodes, OpKind::Relu, &Node::op) == 1);
  CHECK(validate(graph));
}

// The graph fold_float_casts returns is the one of the engine's typed kernels, not a graph for the
// interpreter: an Add with float16 and float operands is refused there (equal types). The graph from before
// the pass stays executable, and that is the one kirari_onnx_info --vulkan --run executes.
TEST_CASE("passes: the graph folded by fold_float_casts is not runnable, the one before it is",
          "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {1, 4, 5, 5}, onnx::kFloat16)
      .weight("w", {4, 1, 1}, {0.5F, 1.0F, -1.0F, 2.0F})
      .node("Cast", {"x"}, {"xf"}, {attr_int("to", onnx::kFloat)})
      .node("Add", {"xf", "w"}, {"s"})
      .node("Cast", {"s"}, {"y"}, {attr_int("to", onnx::kFloat16)})
      .output("y", onnx::kFloat16);
  Graph graph = build(m);
  REQUIRE(optimize(graph));
  Graph folded = graph;
  CHECK(fold_float_casts(folded) == 2);
  Value x = random_floats({1, 4, 5, 5}, 3);
  x.type = DataType::F16;
  for (float& v : x.f) v = kirari::kernels::ref::round_to_half(v);
  const std::vector<NamedValue> inputs{{.name = "x", .value = x}};
  CHECK(run(graph, inputs));
  CHECK_FALSE(run(folded, inputs));
}

// SPAN's gate, Mul(Add(x, r), act(Conv(x))): enters the Conv's epilogue, outputs unchanged.
TEST_CASE("passes: SPAN's gate fuses into the Conv", "[lower][passes]") {
  ModelBuilder m(17);
  m.input("x", {1, 4, 6, 6})
      .weight("w", {4, 4, 3, 3}, sequence(144, -0.3F, 0.3F, 3))
      .weight("b", {4}, {0.1F, -0.2F, 0.05F, 0.0F})
      .node("Conv", {"x", "w", "b"}, {"c"}, {attr_ints("pads", {1, 1, 1, 1})})
      .node("Sigmoid", {"c"}, {"s"})
      .node("Tanh", {"x"}, {"r"})
      .node("Add", {"x", "r"}, {"xr"})
      .node("Mul", {"xr", "s"}, {"y"})
      .output("y");
  const Graph before = build(m);
  Graph after;
  const PassStats stats =
      check_preserved(before, after, {{.name = "x", .value = random_floats({1, 4, 6, 6}, 4)}});
  CHECK(stats.gates == 1);
  CHECK(count_ops(after, OpKind::Mul) == 0);
}

// TemporalFix's window: a rank-5 tensor with a leading 1, read by a Gather and a ReduceMean, brought down to
// rank 4 without changing the outputs.
TEST_CASE("passes: a rank-5 window with a leading 1 is brought down to rank 4", "[lower][passes]") {
  ModelBuilder m(17);
  m.input("x", {1, 14, 4, 4})
      .ints("shape5", {1, 7, 2, 4, 4})
      .initializer(scalar_i64("three", 3))
      .node("Reshape", {"x", "shape5"}, {"window"})
      .node("Gather", {"window", "three"}, {"centre"}, {attr_int("axis", 1)})
      .node("ReduceMean", {"window"}, {"mean"}, {attr_ints("axes", {1}), attr_int("keepdims", 0)})
      .node("Sub", {"centre", "mean"}, {"y"})
      .output("y");
  const Graph before = build(m);
  Graph after;
  const PassStats stats =
      check_preserved(before, after, {{.name = "x", .value = random_floats({1, 14, 4, 4}, 5)}});
  CHECK(stats.ranks > 0);
  for (const Tensor& t : after.tensors) CHECK(t.dims.size() <= 4);
}

TEST_CASE("passes: a rank-5 Slice without axes but with steps keeps its rank", "[lower][passes]") {
  // Its bounds apply to the first axes, the leading 1 included: shifted, they would cut the next one, of the
  // same size here, and the last frame asked for would become the first.
  ModelBuilder m(17);
  m.input("x", {3, 1, 2, 2})
      .ints("shape5", {1, 3, 1, 2, 2})
      .ints("starts", {0, -1})
      .ints("ends", {1, 9})
      .ints("steps", {1, 1})
      .node("Reshape", {"x", "shape5"}, {"window"})
      .node("Slice", {"window", "starts", "ends", "", "steps"}, {"last"})
      .ints("shape3", {1, 2, 2})
      .node("Reshape", {"last", "shape3"}, {"y"})
      .output("y");
  std::vector<float> frames(12);
  std::iota(frames.begin(), frames.end(), 0.0F);
  const std::vector<NamedValue> inputs{{.name = "x", .value = floats({3, 1, 2, 2}, frames)}};
  const Graph before = build(m);
  CHECK(execute1(before, inputs).f == std::vector<float>{8, 9, 10, 11});
  Graph after = before;
  REQUIRE(optimize(after));
  CHECK(execute1(after, inputs).f == std::vector<float>{8, 9, 10, 11});
}
