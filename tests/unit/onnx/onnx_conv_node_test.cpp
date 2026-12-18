// The shapes the native readers check before taking weights (onnx/onnx_conv_node.h): attributes of a
// convolution and of a transposed one, decomposed PReLU, sum of a residual, readers of a weight; each refused
// as soon as a link or an attribute deviates.
#include "onnx/onnx_conv_node.h"

#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

namespace kirari::onnx {
namespace {

namespace ir = lower::onnx;

ir::Node op(std::string type, std::vector<std::string> in, std::string out) {
  return {.name = out, .op_type = std::move(type), .inputs = std::move(in), .outputs = {std::move(out)}};
}

ir::Attribute ints(std::string name, std::vector<std::int64_t> v) {
  return {.name = std::move(name), .type = ir::AttributeType::Ints, .ints = std::move(v)};
}

// The exported PReLU from x to y, with slope 0.25; neg_of: what the Neg reads.
ir::Model prelu(const std::string& neg_of = "x") {
  ir::Model m;
  m.graph.initializers.push_back({.name = "slope", .dims = {1}, .floats = {0.25F}});
  m.graph.nodes = {op("Relu", {"x"}, "pos"), op("Neg", {neg_of}, "neg"), op("Relu", {"neg"}, "neg_relu"),
                   op("Mul", {"slope", "neg_relu"}, "scaled"), op("Sub", {"pos", "scaled"}, "y")};
  return m;
}

}  // namespace

TEST_CASE("Convolution read back: attributes of a Conv and a ConvTranspose", "[onnx]") {
  ir::Node conv = op("Conv", {"x", "w", "b"}, "y");
  conv.attributes = {ints("kernel_shape", {3, 3}), ints("pads", {1, 1, 1, 1}), ints("strides", {2, 2})};
  CHECK(onnx_conv_problem(conv, 3, 2, 1) == nullptr);
  CHECK(std::string(onnx_conv_problem(conv, 3, 1, 1)) == "strides");
  CHECK(std::string(onnx_conv_problem(conv, 3, 2, 0)) == "pads");
  conv.attributes.push_back({.name = "group", .type = ir::AttributeType::Int, .i = 2});
  CHECK(std::string(onnx_conv_problem(conv, 3, 2, 1)) == "group");

  ir::Node up = op("ConvTranspose", {"x", "w", "b"}, "y");
  up.attributes = {ints("kernel_shape", {4, 4}), ints("pads", {1, 1, 1, 1}), ints("strides", {2, 2})};
  CHECK(onnx_conv_problem(up, 4, 2, 1) == nullptr);
  CHECK(std::string(onnx_conv_problem(up, 3, 2, 1)) == "kernel_shape");
  up.attributes.push_back(ints("output_padding", {1, 1}));
  CHECK(std::string(onnx_conv_problem(up, 4, 2, 1)) == "output_padding");
}

TEST_CASE("PReLU read back: Sub(Relu(x), Mul(slope, Relu(Neg(x)))), and nothing else", "[onnx]") {
  const ir::Model good = prelu();
  const OnnxView view(good);
  const auto found = onnx_prelu(view, "y");
  REQUIRE(found);
  CHECK(found->slope == 0.25F);
  CHECK(found->input == "x");
  CHECK_FALSE(onnx_prelu(view, "pos"));  // a Relu alone

  // The Neg reads another tensor: it is no longer a PReLU of x.
  const ir::Model other = prelu("z");
  CHECK_FALSE(onnx_prelu(OnnxView(other), "y"));
  // The slope is not a constant with one value.
  ir::Model wide = prelu();
  wide.graph.initializers[0].floats = {0.25F, 0.5F};
  CHECK_FALSE(onnx_prelu(OnnxView(wide), "y"));
}

TEST_CASE("Sum of a residual and readers of a weight", "[onnx]") {
  ir::Model m;
  m.graph.nodes = {op("Conv", {"x", "w", "b"}, "c"), op("Add", {"x", "c"}, "s"),
                   op("Conv", {"s", "w2", "b2"}, "c2"), op("Add", {"c2", "s"}, "s2"),
                   op("Relu", {"c2"}, "r")};
  const OnnxView view(m);
  const ir::Node* sum = onnx_sum_of(view, "c", "x");
  REQUIRE(sum != nullptr);
  CHECK(sum->outputs[0] == "s");
  CHECK(onnx_sum_of(view, "c", "z") == nullptr);   // another residual
  CHECK(onnx_sum_of(view, "c2", "s") == nullptr);  // c2 has two readers
  CHECK(onnx_convs_of(view, "w", "b", "Conv").size() == 1);
  CHECK(onnx_convs_of(view, "w", "b", "ConvTranspose").empty());
  CHECK(onnx_convs_of(view, "w", "autre", "Conv").empty());  // the bias is not its own
}

}  // namespace kirari::onnx
