#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "lower/onnx_model.h"
#include "onnx_builder.h"

using kirari::RefusalCode;
using namespace kirari::lower;
using test::ModelBuilder;
using test::ProtoWriter;

namespace {

// A valid model whose only initializer is tensor.
std::vector<std::byte> model_with(const ProtoWriter& tensor) {
  ModelBuilder m;
  m.input("x", {1}).initializer(tensor).node("Add", {"x", "w"}, {"y"}).output("y");
  return m.bytes();
}

std::expected<onnx::Tensor, kirari::Refusal> read_initializer(const ProtoWriter& tensor) {
  auto model = onnx::read_onnx(model_with(tensor));
  if (!model) return std::unexpected(model.error());
  REQUIRE(model->graph.initializers.size() == 1);
  return model->graph.initializers[0];
}

RefusalCode refusal_of(const ProtoWriter& tensor) {
  auto read = read_initializer(tensor);
  REQUIRE_FALSE(read);
  return read.error().code;
}

}  // namespace

TEST_CASE("onnx: complete ModelProto read back field by field", "[lower][onnx]") {
  ModelBuilder m(13);
  m.input("img", {1, 3, -1, -1})
      .weight("w", {2, 3, 1, 1}, {1, 2, 3, 4, 5, 6})
      .node("Conv", {"img", "w", ""}, {"y"},
            {test::attr_ints("strides", {1, 1}), test::attr_int("group", 1), test::attr_float("alpha", 0.25F),
             test::attr_string("auto_pad", "NOTSET"), test::attr_floats("scales", {1.5F, 2.0F})})
      .output("y");
  m.graph().bytes(2, "network");
  auto model = onnx::read_onnx(m.bytes());
  REQUIRE(model);
  CHECK(model->ir_version == 8);
  CHECK(model->producer_name == "kirari-test");
  REQUIRE(model->opsets.size() == 1);
  CHECK(model->opsets[0].domain.empty());
  CHECK(model->opsets[0].version == 13);

  const onnx::Graph& g = model->graph;
  CHECK(g.name == "network");
  REQUIRE(g.inputs.size() == 1);
  CHECK(g.inputs[0].name == "img");
  CHECK(g.inputs[0].elem_type == onnx::kFloat);
  CHECK(g.inputs[0].has_shape);
  CHECK(g.inputs[0].dims == std::vector<std::int64_t>{1, 3, -1, -1});
  CHECK(g.inputs[0].symbols == std::vector<std::string>{"", "", "d2", "d3"});
  REQUIRE(g.outputs.size() == 1);
  CHECK_FALSE(g.outputs[0].has_shape);

  REQUIRE(g.nodes.size() == 1);
  const onnx::Node& conv = g.nodes[0];
  CHECK(conv.op_type == "Conv");
  CHECK(conv.inputs == std::vector<std::string>{"img", "w", ""});
  CHECK(conv.outputs == std::vector<std::string>{"y"});
  REQUIRE(conv.attributes.size() == 5);
  CHECK(conv.attributes[0].type == onnx::AttributeType::Ints);
  CHECK(conv.attributes[0].ints == std::vector<std::int64_t>{1, 1});
  CHECK(conv.attributes[1].i == 1);
  CHECK(conv.attributes[2].f == 0.25F);
  CHECK(conv.attributes[3].s == "NOTSET");
  CHECK(conv.attributes[4].floats == std::vector<float>{1.5F, 2.0F});

  REQUIRE(g.initializers.size() == 1);
  CHECK(g.initializers[0].name == "w");
  CHECK(g.initializers[0].dims == std::vector<std::int64_t>{2, 3, 1, 1});
  CHECK(g.initializers[0].floats == std::vector<float>{1, 2, 3, 4, 5, 6});
}

TEST_CASE("onnx: attribute integers packed or one by one, same read", "[lower][onnx]") {
  // torch.onnx writes attribute ints one varint per integer: that is the form of the shipped models.
  ModelBuilder m(13);
  m.input("img", {1, 3, 8, 8})
      .weight("w", {2, 3, 3, 3}, std::vector<float>(54, 0.5F))
      .node("Conv", {"img", "w", ""}, {"y"},
            {test::attr_ints_unpacked("pads", {1, 0, 1, 2}), test::attr_ints("strides", {2, 1}),
             test::attr_ints_unpacked("kernel_shape", {3, 3})})
      .output("y");
  auto model = onnx::read_onnx(m.bytes());
  REQUIRE(model);
  REQUIRE(model->graph.nodes.size() == 1);
  const auto& attrs = model->graph.nodes[0].attributes;
  REQUIRE(attrs.size() == 3);
  CHECK(attrs[0].type == onnx::AttributeType::Ints);
  CHECK(attrs[0].ints == std::vector<std::int64_t>{1, 0, 1, 2});
  CHECK(attrs[1].ints == std::vector<std::int64_t>{2, 1});
  CHECK(attrs[2].ints == std::vector<std::int64_t>{3, 3});
}

TEST_CASE("onnx: FLOAT in float_data, element by element or packed", "[lower][onnx]") {
  ProtoWriter t = test::tensor_header("w", onnx::kFloat, std::vector<std::int64_t>{3});
  t.f32(4, 1.0F).packed_floats(4, std::vector<float>{2.0F, -0.5F});
  auto read = read_initializer(t);
  REQUIRE(read);
  CHECK(read->floats == std::vector<float>{1.0F, 2.0F, -0.5F});
}

TEST_CASE("onnx: raw FLOAT16 and in int32_data, exact conversion", "[lower][onnx]") {
  // Four by four by the processor's own conversion, the last three one by one: a subnormal among each.
  const std::vector<float> values{1.0F,        -2.5F, 65504.0F, 6.103515625e-05F, 0.0F,        0x1p-24F,
                                  -0x1.8p-20F, -0.0F, 0.5F,     -65504.0F,        0x1.ff8p-15F};
  auto raw = read_initializer(test::tensor_f16("w", {11}, values));
  REQUIRE(raw);
  CHECK(raw->data_type == onnx::kFloat16);
  CHECK(raw->floats == values);

  ProtoWriter words = test::tensor_header("w", onnx::kFloat16, std::vector<std::int64_t>{2});
  words.packed_varints(5, std::vector<std::int64_t>{0x3C00, 0xC100});  // 1.0 and -2.5
  auto typed = read_initializer(words);
  REQUIRE(typed);
  CHECK(typed->floats == std::vector<float>{1.0F, -2.5F});

  ProtoWriter wide = test::tensor_header("w", onnx::kFloat16, std::vector<std::int64_t>{1});
  wide.packed_varints(5, std::vector<std::int64_t>{0x10000});
  CHECK(refusal_of(wide) == RefusalCode::OnnxMalformed);
}

TEST_CASE("onnx: raw or typed INT64 and INT32", "[lower][onnx]") {
  std::string raw64;
  ProtoWriter::append_le(raw64, static_cast<std::uint64_t>(-3), 8);
  ProtoWriter::append_le(raw64, 1ULL << 40U, 8);
  auto i64 =
      read_initializer(test::tensor_header("w", onnx::kInt64, std::vector<std::int64_t>{2}).bytes(9, raw64));
  REQUIRE(i64);
  CHECK(i64->ints == std::vector<std::int64_t>{-3, std::int64_t{1} << 40});

  auto typed = read_initializer(test::tensor_i64("w", {3}, std::vector<std::int64_t>{-1, 0, 7}));
  REQUIRE(typed);
  CHECK(typed->ints == std::vector<std::int64_t>{-1, 0, 7});

  std::string raw32;
  ProtoWriter::append_le(raw32, 0xFFFFFFFEU, 4);
  auto i32 =
      read_initializer(test::tensor_header("w", onnx::kInt32, std::vector<std::int64_t>{1}).bytes(9, raw32));
  REQUIRE(i32);
  CHECK(i32->ints == std::vector<std::int64_t>{-2});

  ProtoWriter words = test::tensor_header("w", onnx::kInt32, std::vector<std::int64_t>{2});
  words.varint(5, 4).varint(5, -9);
  auto i32_typed = read_initializer(words);
  REQUIRE(i32_typed);
  CHECK(i32_typed->ints == std::vector<std::int64_t>{4, -9});

  // A typed value outside 32 bits is refused, not truncated further on.
  for (const std::int64_t beyond : {std::int64_t{1} << 31, -(std::int64_t{1} << 31) - 1}) {
    ProtoWriter wide32 = test::tensor_header("w", onnx::kInt32, std::vector<std::int64_t>{1});
    wide32.varint(5, beyond);
    auto refused = read_initializer(wide32);
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::OnnxMalformed);
  }
}

TEST_CASE("onnx: an oversized list of typed integers is refused before being read", "[lower][onnx]") {
  // 2^24 + 1 one-byte integers. Read, they would cost eight times the field's size.
  const std::vector<std::int64_t> zeros((std::size_t{1} << 24U) + 1, 0);
  auto refused = read_initializer(
      test::tensor_i64("w", {static_cast<std::int64_t>(zeros.size())}, std::span<const std::int64_t>(zeros)));
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::OnnxMalformed);
  CHECK(refused.error().detail.contains("too many"));
  // Just below the bound, the list is read.
  const std::vector<std::int64_t> fits(1024, 3);
  CHECK(read_initializer(test::tensor_i64("w", {1024}, std::span<const std::int64_t>(fits))));
}

TEST_CASE("onnx: external weights refused with their own refusal", "[lower][onnx]") {
  ProtoWriter external = test::tensor_header("w", onnx::kFloat, std::vector<std::int64_t>{1});
  external.message(13, ProtoWriter{}.bytes(1, "location").bytes(2, "weights.bin")).varint(14, 1);
  auto read = read_initializer(external);
  REQUIRE_FALSE(read);
  CHECK(read.error().code == RefusalCode::OnnxExternalData);
  CHECK(read.error().detail.find('w') != std::string::npos);

  ProtoWriter location_only = test::tensor_header("w", onnx::kFloat, std::vector<std::int64_t>{1});
  location_only.varint(14, 1);
  CHECK(refusal_of(location_only) == RefusalCode::OnnxExternalData);
}

TEST_CASE("onnx: data inconsistent with the shape refused", "[lower][onnx]") {
  // Too few raw bytes.
  CHECK(refusal_of(test::tensor_header("w", onnx::kFloat, std::vector<std::int64_t>{2}).bytes(9, "abcd")) ==
        RefusalCode::OnnxMalformed);
  // Raw bytes that are not a multiple of an element's size.
  CHECK(refusal_of(test::tensor_header("w", onnx::kFloat16, std::vector<std::int64_t>{1}).bytes(9, "abc")) ==
        RefusalCode::OnnxMalformed);
  // Too many typed values.
  ProtoWriter many = test::tensor_header("w", onnx::kFloat, std::vector<std::int64_t>{1});
  many.packed_floats(4, std::vector<float>{1.0F, 2.0F});
  CHECK(refusal_of(many) == RefusalCode::OnnxMalformed);
  // Both raw and typed.
  ProtoWriter both = test::tensor_f32("w", {1}, std::vector<float>{1.0F});
  both.f32(4, 1.0F);
  CHECK(refusal_of(both) == RefusalCode::OnnxMalformed);
  // Values in the field of another type.
  ProtoWriter wrong = test::tensor_header("w", onnx::kInt64, std::vector<std::int64_t>{1});
  wrong.f32(4, 1.0F);
  CHECK(refusal_of(wrong) == RefusalCode::OnnxMalformed);
  // Negative dimension, and a shape whose product overflows: refused without allocation.
  CHECK(refusal_of(test::tensor_header("w", onnx::kFloat, std::vector<std::int64_t>{-1})) ==
        RefusalCode::OnnxMalformed);
  CHECK(refusal_of(test::tensor_header("w", onnx::kFloat, std::vector<std::int64_t>{1 << 20, 1 << 20})) ==
        RefusalCode::OnnxMalformed);
}

TEST_CASE("onnx: types and constructs outside the subset refused", "[lower][onnx]") {
  constexpr std::int32_t kDouble = 11;
  CHECK(refusal_of(test::tensor_header("w", kDouble, std::vector<std::int64_t>{1}).bytes(9, "12345678")) ==
        RefusalCode::OnnxUnsupported);
  ProtoWriter segment = test::tensor_f32("w", {1}, std::vector<float>{1.0F});
  segment.message(3, ProtoWriter{}.varint(1, 0).varint(2, 1));
  CHECK(refusal_of(segment) == RefusalCode::OnnxUnsupported);

  ModelBuilder sparse;
  sparse.input("x", {1}).node("Relu", {"x"}, {"y"}).output("y");
  sparse.graph().message(15, ProtoWriter{});
  CHECK(onnx::read_onnx(sparse.bytes()).error().code == RefusalCode::OnnxUnsupported);

  // Input of a non-tensor type (sequence: TypeProto field 4).
  ModelBuilder sequence;
  sequence.node("Relu", {"x"}, {"y"}).output("y");
  sequence.graph().message(11,
                           ProtoWriter{}.bytes(1, "x").message(2, ProtoWriter{}.message(4, ProtoWriter{})));
  CHECK(onnx::read_onnx(sequence.bytes()).error().code == RefusalCode::OnnxUnsupported);

  ModelBuilder function_ref;
  function_ref.input("x", {1})
      .node("LeakyRelu", {"x"}, {"y"}, {ProtoWriter{}.bytes(1, "alpha").bytes(21, "a").varint(20, 1)})
      .output("y");
  CHECK(onnx::read_onnx(function_ref.bytes()).error().code == RefusalCode::OnnxUnsupported);
}

TEST_CASE("onnx: ModelProto without a graph or with two graphs refused", "[lower][onnx]") {
  ProtoWriter none;
  none.varint(1, 8).message(8, ProtoWriter{}.varint(2, 17));
  CHECK(onnx::read_onnx(none.data()).error().code == RefusalCode::OnnxMalformed);

  ModelBuilder m;
  m.input("x", {1}).node("Relu", {"x"}, {"y"}).output("y");
  ProtoWriter twice = m.model();
  twice.message(7, ProtoWriter{});
  CHECK(onnx::read_onnx(twice.data()).error().code == RefusalCode::OnnxMalformed);

  CHECK(onnx::read_onnx({}).error().code == RefusalCode::OnnxMalformed);
}

TEST_CASE("onnx: unknown fields ignored, wire types checked", "[lower][onnx]") {
  ModelBuilder m;
  m.input("x", {2}).node("Relu", {"x"}, {"y"}).output("y");
  m.graph().varint(9999, 5).fixed64(13, 7).bytes(10, "documentation");
  ProtoWriter model = m.model();
  model.bytes(6, "doc").fixed32(20, 1);
  auto read = onnx::read_onnx(model.data());
  REQUIRE(read);
  CHECK(read->graph.nodes.size() == 1);

  // The graph announced as a varint instead of a message.
  ProtoWriter bad;
  bad.varint(7, 1);
  CHECK(onnx::read_onnx(bad.data()).error().code == RefusalCode::OnnxMalformed);
  // A node name as fixed32.
  ModelBuilder name;
  name.input("x", {1}).output("y");
  name.graph().message(1, ProtoWriter{}.fixed32(3, 0).bytes(4, "Relu"));
  CHECK(onnx::read_onnx(name.bytes()).error().code == RefusalCode::OnnxMalformed);
}

// A dimension without a value or a name is -1, and an input that is also an initializer is not a real input
// (checked in import_test).
TEST_CASE("onnx: a dimension without a value or a name is unknown", "[lower][onnx]") {
  ModelBuilder m;
  m.node("Relu", {"x"}, {"y"}).output("y");
  ProtoWriter shape;
  shape.message(1, ProtoWriter{}.varint(1, 1)).message(1, ProtoWriter{});
  ProtoWriter tensor_type;
  tensor_type.varint(1, onnx::kFloat16).message(2, shape);
  m.graph().message(11, ProtoWriter{}.bytes(1, "x").message(2, ProtoWriter{}.message(1, tensor_type)));
  auto read = onnx::read_onnx(m.bytes());
  REQUIRE(read);
  REQUIRE(read->graph.inputs.size() == 1);
  CHECK(read->graph.inputs[0].elem_type == onnx::kFloat16);
  CHECK(read->graph.inputs[0].dims == std::vector<std::int64_t>{1, -1});
  CHECK(read->graph.inputs[0].symbols == std::vector<std::string>{"", "?"});
}

TEST_CASE("onnx: nodes, initializers, inputs and dimensions are capped", "[lower][onnx]") {
  // An empty two-byte node costs more than two hundred in memory.
  {
    std::string empty_nodes;
    for (std::size_t k = 0; k < (std::size_t{1} << 20U) + 1; ++k) empty_nodes.append("\x0a\x00", 2);
    ProtoWriter graph;
    graph.append(empty_nodes);
    ProtoWriter model;
    model.message(7, graph);
    auto refused = onnx::read_onnx(model.data());
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::OnnxMalformed);
    CHECK(refused.error().detail.contains("too many nodes"));
  }
  // A rank of 8 is read, 9 is refused from the dimension that exceeds it, without accumulating empty
  // dimensions.
  {
    ModelBuilder ok;
    ok.input("x", std::vector<std::int64_t>(8, 1)).node("Relu", {"x"}, {"y"}).output("y");
    CHECK(onnx::read_onnx(ok.bytes()));
    ModelBuilder deep;
    deep.input("x", std::vector<std::int64_t>(9, 1)).node("Relu", {"x"}, {"y"}).output("y");
    auto refused = onnx::read_onnx(deep.bytes());
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::OnnxMalformed);
    CHECK(refused.error().detail.contains("rank"));
  }
  // Empty dimensions by the hundreds of thousands: refused, not allocated.
  {
    ProtoWriter shape;
    for (std::size_t k = 0; k < 200000; ++k) shape.append(std::string("\x0a\x00", 2));
    ProtoWriter tensor_type;
    tensor_type.varint(1, onnx::kFloat).message(2, shape);
    ProtoWriter info;
    info.bytes(1, "x").message(2, ProtoWriter{}.message(1, tensor_type));
    ProtoWriter graph;
    graph.message(11, info);
    ProtoWriter model;
    model.message(7, graph);
    auto refused = onnx::read_onnx(model.data());
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::OnnxMalformed);
  }
}

TEST_CASE("onnx: an attribute given twice on a node is refused (F14-08)", "[lower][onnx]") {
  ModelBuilder m;
  m.input("x", {1, 1, 4, 4})
      .node("MaxPool", {"x"}, {"y"},
            {test::attr_ints("kernel_shape", {2, 2}), test::attr_ints("pads", {0, 0, 0, 0}),
             test::attr_ints("pads", {1, 1, 1, 1})})
      .output("y");
  const auto model = onnx::read_onnx(m.bytes());
  REQUIRE_FALSE(model);
  CHECK(model.error().code == RefusalCode::OnnxMalformed);
}

TEST_CASE("onnx: lists spread over nodes, each under its cap, are refused past the budget (F14-01)",
          "[lower][onnx]") {
  // Two nodes of 2^20 - 1 empty inputs each: 4 MiB of file, 64 MiB of strings. Each list stays under
  // kMaxStrings; the whole asked sixteen times the file's size.
  std::string inputs;
  for (std::size_t k = 0; k + 1 < (std::size_t{1} << 20U); ++k) inputs.append("\x0a\x00", 2);
  ProtoWriter node;
  node.append(inputs);
  ProtoWriter graph;
  graph.message(1, node).message(1, node);
  ProtoWriter model;
  model.message(7, graph);
  const auto refused = onnx::read_onnx(model.data());
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::OnnxMalformed);
  CHECK(refused.error().detail.contains("lists larger than the file allows"));
}
