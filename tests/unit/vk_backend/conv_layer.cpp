// The Conv under test and what surrounds it; the contract is in conv_layer.h.
#include "conv_layer.h"

#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "lower/import.h"
#include "lower/ir.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using kirari::lower::test::attr_float;
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_ints;
using kirari::lower::test::attr_string;
using kirari::lower::test::ModelBuilder;

namespace kirari::gpu::vk::test {
namespace {

// The residual r of the ends that have one, made before the Conv under test as a network does: a gate can
// only be fused with the Conv before it if its residual exists by then.
void add_residual(ModelBuilder& m, const Layer& layer) {
  if (layer.end != End::Residual && layer.end != End::Gate && layer.end != End::Block &&
      layer.end != End::BlockCat)
    return;
  add_weight(m, "wr", {layer.cout, kLayerInputs, 1, 1}, true, 64, 0.3F);
  m.node("Conv", {"x", "wr"}, {"cr"}).node("Relu", {"cr"}, {"r"});
}

// The end of "tested": the name of the tensor it gives.
std::string add_end(ModelBuilder& m, const Layer& layer) {
  switch (layer.end) {
    case End::Output:
    case End::Plain:
      return "tested";
    case End::Relu:
      m.node("Relu", {"tested"}, {"e"});
      break;
    case End::Leaky:
      m.node("LeakyRelu", {"tested"}, {"e"}, {attr_float("alpha", 0.2F)});
      break;
    case End::Residual:
      m.node("Add", {"tested", "r"}, {"s"}).node("LeakyRelu", {"s"}, {"e"}, {attr_float("alpha", 0.2F)});
      break;
    case End::Same:
      m.node("Add", {"tested", "r0"}, {"s"}).node("LeakyRelu", {"s"}, {"e"}, {attr_float("alpha", 0.2F)});
      break;
    case End::PRelu:
      add_weight(m, "slope", {layer.cout, 1, 1}, true, 65);
      m.node("PRelu", {"tested", "slope"}, {"e"});
      break;
    case End::Gate:
      m.node("Tanh", {"tested"}, {"a"}).node("Add", {"r0", "r"}, {"s"}).node("Mul", {"s", "a"}, {"e"});
      break;
    case End::Block:
    case End::BlockCat:
      add_weight(m, "w3", {layer.cout, layer.cout, 1, 1}, true, 68, 0.2F);
      add_weight(m, "b3", {layer.cout}, true, 69);
      m.node("Conv", {"tested", "w3", "b3"}, {"c3"}).node("Tanh", {"c3"}, {"a"});
      m.node("Add", {"tested", "r"}, {"s"}).node("Mul", {"s", "a"}, {"e"});
      if (layer.end == End::Block) break;
      m.node("Concat", {"r", "e"}, {"joined"}, {attr_int("axis", 1)});
      return "joined";
    case End::SpaceDcr:
    case End::SpaceCrd:
      m.node("DepthToSpace", {"tested"}, {"e"},
             {attr_int("blocksize", 2), attr_string("mode", layer.end == End::SpaceCrd ? "CRD" : "DCR")});
      break;
  }
  return "e";
}

}  // namespace

kirari::lower::Graph conv_layer(const Layer& layer) {
  ModelBuilder m;
  m.input("x", {layer.n, kLayerInputs, layer.h, layer.w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w0", {layer.cin, kLayerInputs, 1, 1}, true, 61, 0.4F);
  add_weight(m, "w1", {layer.cout, layer.cin, layer.kh, layer.kw}, true, 62, 0.1F);
  add_weight(m, "b1", {layer.cout}, true, 63);
  if (layer.leaky_input) {
    add_weight(m, "wz", {4, layer.cin, 1, 1}, true, 67);
    m.node("Conv", {"x", "w0"}, {"r0"}).node("Conv", {"r0", "wz"}, {"z"});
    m.node("LeakyRelu", {"r0"}, {"i0"}, {attr_float("alpha", 0.25F)});
  } else {
    m.node("Conv", {"x", "w0"}, {"c0"}).node("Relu", {"c0"}, {"r0"});
  }
  add_residual(m, layer);
  const std::int64_t py = layer.kh / 2 * layer.dilation;
  const std::int64_t px = layer.kw / 2 * layer.dilation;
  m.node("Conv", {layer.leaky_input ? "i0" : "r0", "w1", "b1"}, {"tested"},
         {attr_ints("pads", {py, px, py, px}), attr_ints("strides", {layer.stride, layer.stride}),
          attr_ints("dilations", {layer.dilation, layer.dilation})});
  std::string last = add_end(m, layer);
  const bool space = layer.end == End::SpaceDcr || layer.end == End::SpaceCrd;
  if (layer.end != End::Output && (!space || layer.space_read)) {
    const std::int64_t read = layer.end == End::BlockCat ? 2 * layer.cout
                              : space                    ? layer.cout / 4
                                                         : layer.cout;
    add_weight(m, "w2", {12, read, 1, 1}, true, 66);
    m.node("Conv", {last, "w2"}, {"y"});
    last = "y";
  }
  m.output(last, kirari::lower::onnx::kFloat16);
  if (layer.leaky_input) m.output("z", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  const auto stats = require_value(kirari::lower::optimize(graph));
  REQUIRE(stats.input_activations == (layer.leaky_input ? 1 : 0));
  return graph;
}

// The one whose bias is b1.
std::size_t tested_node(const kirari::lower::Graph& graph) {
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const kirari::lower::Node& n = graph.nodes[k];
    if (n.op != kirari::lower::OpKind::Conv || n.inputs.size() <= kirari::lower::kConvB) continue;
    const kirari::lower::TensorId b = n.inputs[kirari::lower::kConvB];
    if (b != kirari::lower::kNoTensor && graph.tensors[b].name == "b1") return k;
  }
  FAIL("the Conv under test is not in the graph");
  return 0;
}

}  // namespace kirari::gpu::vk::test
