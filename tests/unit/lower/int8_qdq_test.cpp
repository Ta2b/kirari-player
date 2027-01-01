// Unit tests for native symmetric INT8 IR support (DataType::I8, QuantizeLinear/DequantizeLinear,
// fuse_int8_convs, and 2x smaller memory_plan allocations vs FP16).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "lower/graph.h"
#include "lower/interpreter.h"
#include "lower/ir.h"
#include "lower/memory_plan.h"
#include "lower/passes.h"

using namespace kirari::lower;

namespace {

TensorId add_const_f32(Graph& g, std::string name, Dims dims, std::vector<float> values) {
  Value val{.type = DataType::F32, .dims = dims, .f = std::move(values)};
  return add_tensor(g, Tensor{.name = std::move(name),
                              .kind = TensorKind::Constant,
                              .type = DataType::F32,
                              .dims = std::move(dims),
                              .known = true,
                              .value = std::move(val)});
}

TensorId add_const_i8(Graph& g, std::string name, Dims dims, std::vector<std::int64_t> values) {
  Value val{.type = DataType::I8, .dims = dims, .i = std::move(values)};
  return add_tensor(g, Tensor{.name = std::move(name),
                              .kind = TensorKind::Constant,
                              .type = DataType::I8,
                              .dims = std::move(dims),
                              .known = true,
                              .value = std::move(val)});
}

TensorId add_act(Graph& g, std::string name, DataType type, Dims dims, Layout layout = Layout::Nhwc16) {
  return add_tensor(g, Tensor{.name = std::move(name),
                              .kind = TensorKind::Activation,
                              .type = type,
                              .dims = std::move(dims),
                              .known = true,
                              .layout = layout});
}

Graph build_qdq_conv_graph(std::int64_t c, std::int64_t h, std::int64_t w, float sx, float sy,
                           bool fuse_out_q) {
  Graph g;
  const Dims img{1, c, h, w};
  const TensorId x = add_tensor(g, Tensor{.name = "x",
                                          .kind = TensorKind::Input,
                                          .type = DataType::F32,
                                          .dims = img,
                                          .known = true,
                                          .layout = Layout::Nhwc16});
  g.inputs.push_back(x);

  const TensorId sx_id = add_const_f32(g, "sx", {1}, {sx});
  const TensorId zx_id = add_const_i8(g, "zx", {1}, {0});
  const TensorId qx = add_act(g, "qx", DataType::I8, img);
  const TensorId dqx = add_act(g, "dqx", DataType::F32, img);

  g.nodes.push_back(Node{.name = "q_in", .op = OpKind::QuantizeLinear, .attrs = NoAttrs{},
                         .inputs = {x, sx_id, zx_id}, .outputs = {qx}});
  g.nodes.push_back(Node{.name = "dq_in", .op = OpKind::DequantizeLinear, .attrs = NoAttrs{},
                         .inputs = {qx, sx_id, zx_id}, .outputs = {dqx}});

  std::vector<std::int64_t> w_i8(static_cast<std::size_t>(c * c), 0);
  for (std::int64_t o = 0; o < c; ++o) {
    for (std::int64_t i = 0; i < c; ++i) {
      w_i8[static_cast<std::size_t>(o * c + i)] = (o == i) ? 10 : ((i % 3) - 1);
    }
  }
  const TensorId wq = add_const_i8(g, "w_i8", {c, c, 1, 1}, std::move(w_i8));
  const TensorId ws = add_const_f32(g, "w_scale", {c}, std::vector<float>(static_cast<std::size_t>(c), 0.05F));
  const TensorId wz = add_const_i8(g, "w_zp", {c}, std::vector<std::int64_t>(static_cast<std::size_t>(c), 0));
  const TensorId wdq = add_act(g, "w_dq", DataType::F32, {c, c, 1, 1}, Layout::Nchw);
  g.nodes.push_back(Node{.name = "dq_w", .op = OpKind::DequantizeLinear, .attrs = NoAttrs{},
                         .inputs = {wq, ws, wz}, .outputs = {wdq}});

  const TensorId y_raw = add_act(g, "y_raw", DataType::F32, img);
  g.nodes.push_back(Node{.name = "conv0",
                         .op = OpKind::Conv,
                         .attrs = ConvAttrs{.kernel = {1, 1}, .strides = {1, 1}, .dilations = {1, 1},
                                            .pads = {0, 0, 0, 0}, .group = 1},
                         .inputs = {dqx, wdq},
                         .outputs = {y_raw}});

  if (fuse_out_q) {
    const TensorId sy_id = add_const_f32(g, "sy", {1}, {sy});
    const TensorId zy_id = add_const_i8(g, "zy", {1}, {0});
    const TensorId qy = add_act(g, "qy", DataType::I8, img);
    const TensorId dqy = add_act(g, "dqy", DataType::F32, img);
    g.nodes.push_back(Node{.name = "q_out", .op = OpKind::QuantizeLinear, .attrs = NoAttrs{},
                           .inputs = {y_raw, sy_id, zy_id}, .outputs = {qy}});
    g.nodes.push_back(Node{.name = "dq_out", .op = OpKind::DequantizeLinear, .attrs = NoAttrs{},
                           .inputs = {qy, sy_id, zy_id}, .outputs = {dqy}});
    g.outputs.push_back(dqy);
  } else {
    g.outputs.push_back(y_raw);
  }
  return g;
}

}  // namespace

TEST_CASE("INT8 Q/DQ fusion folds weights and eliminates intermediate DQ/Q nodes", "[lower][int8]") {
  Graph g = build_qdq_conv_graph(16, 4, 4, 0.02F, 0.04F, true);
  REQUIRE(validate(g).has_value());

  std::vector<float> input_vals(16 * 4 * 4);
  for (std::size_t i = 0; i < input_vals.size(); ++i)
    input_vals[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.05F;
  const std::vector<NamedValue> inputs{{"x", Value{.type = DataType::F32, .dims = {1, 16, 4, 4}, .f = input_vals}}};

  const auto ref = run(g, inputs);
  REQUIRE(ref.has_value());

  const int fused = fuse_int8_convs(g);
  CHECK(fused >= 3);
  REQUIRE(validate(g).has_value());
  // Expect: QuantizeLinear -> Conv(in_scale, out_scale) -> DequantizeLinear (3 nodes).
  REQUIRE(g.nodes.size() == 3);
  CHECK(g.nodes[0].op == OpKind::QuantizeLinear);
  CHECK(g.nodes[1].op == OpKind::Conv);
  CHECK(g.nodes[2].op == OpKind::DequantizeLinear);

  const auto& attrs = std::get<ConvAttrs>(g.nodes[1].attrs);
  CHECK(attrs.in_scale == 0.02F);
  CHECK(attrs.out_scale == 0.04F);
  CHECK(g.tensors[g.nodes[1].outputs[0]].type == DataType::I8);
  CHECK(g.tensors[g.nodes[1].outputs[0]].quant.scale == 0.04F);

  const auto got = run(g, inputs);
  REQUIRE(got.has_value());
  REQUIRE((*got)[0].value.f.size() == (*ref)[0].value.f.size());
  for (std::size_t i = 0; i < (*ref)[0].value.f.size(); ++i) {
    CHECK(std::fabs((*got)[0].value.f[i] - (*ref)[0].value.f[i]) <= 1e-5F);
  }
}

TEST_CASE("DataType::I8 activations use exactly half the memory of FP16 in plan_memory", "[lower][int8]") {
  const auto make_chain = [](DataType type) {
    Graph g;
    const Dims dims{1, 64, 32, 32};
    const TensorId x = add_tensor(g, Tensor{.name = "x", .kind = TensorKind::Input, .type = type,
                                            .dims = dims, .known = true});
    const TensorId y = add_act(g, "y", type, dims);
    g.inputs.push_back(x);
    g.outputs.push_back(y);
    g.nodes.push_back(Node{.name = "id", .op = OpKind::Identity, .attrs = NoAttrs{},
                           .inputs = {x}, .outputs = {y}});
    return g;
  };
  const auto i8_plan = plan_memory(make_chain(DataType::I8), 256);
  const auto f16_plan = plan_memory(make_chain(DataType::F16), 256);
  REQUIRE(i8_plan.has_value());
  REQUIRE(f16_plan.has_value());
  CHECK(i8_plan->io_bytes * 2 == f16_plan->io_bytes);
}
