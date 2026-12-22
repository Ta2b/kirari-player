// The stacked input of an ONNX graph split into images (TemporalFix), on a hand-written model.
#include "onnx/onnx_frames.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "onnx/onnx_outputs.h"
#include "onnx/onnx_scan.h"
#include "onnx/onnx_split.h"
#include "support.h"

namespace kirari::onnx {
namespace {

using Bytes = std::vector<std::byte>;

void varint(Bytes& out, std::uint64_t v) {
  while (v >= 0x80U) {
    out.push_back(static_cast<std::byte>((v & 0x7fU) | 0x80U));
    v >>= 7U;
  }
  out.push_back(static_cast<std::byte>(v));
}
void delimited(Bytes& out, std::uint32_t number, const Bytes& payload) {
  varint(out, (std::uint64_t{number} << 3U) | 2U);
  varint(out, payload.size());
  out.insert(out.end(), payload.begin(), payload.end());
}
Bytes text(std::string_view s) {
  return {reinterpret_cast<const std::byte*>(s.data()),
          reinterpret_cast<const std::byte*>(s.data()) + s.size()};
}

// A fixed dimension, or a named one (value 0).
Bytes value(std::string_view name, std::initializer_list<std::int64_t> dims, std::string_view param = {}) {
  Bytes shape;
  for (const std::int64_t d : dims) {
    Bytes dim;
    if (d > 0) {
      varint(dim, (1U << 3U) | 0U);
      varint(dim, static_cast<std::uint64_t>(d));
    } else {
      delimited(dim, 2, text(param));
    }
    delimited(shape, 1, dim);
  }
  Bytes tensor;
  varint(tensor, (1U << 3U) | 0U);
  varint(tensor, 10);
  delimited(tensor, 2, shape);
  Bytes type;
  delimited(type, 1, tensor);
  Bytes info;
  delimited(info, 1, text(name));
  delimited(info, 2, type);
  return info;
}

Bytes node(std::string_view input, std::string_view output, std::string_view op) {
  Bytes n;
  delimited(n, 1, text(input));
  delimited(n, 2, text(output));
  delimited(n, 4, text(op));
  return n;
}

// input (1 × 21 × 8 × 12) → Relu → output.
Bytes model(std::int64_t height = 8) {
  Bytes graph;
  delimited(graph, 1, node("input", "a", "Relu"));
  delimited(graph, 1, node("a", "output", "Identity"));
  delimited(graph, 2, text("pile"));
  delimited(graph, 11, value("input", {1, 21, height, 12}, "height"));
  delimited(graph, 12, value("output", {1, 3, height, 12}, "height"));
  Bytes out;
  varint(out, (1U << 3U) | 0U);
  varint(out, 9);
  delimited(out, 7, graph);
  return out;
}

TEST_CASE("The stacked input becomes seven frames, which the head Concat rebuilds", "[onnx][onnx]") {
  const auto split = with_frame_inputs(model(), "input", 7);
  REQUIRE(split);
  const auto scanned = scan_onnx(*split);
  REQUIRE(scanned);
  REQUIRE(scanned->inputs.size() == 7);
  for (int k = 0; k < 7; ++k) {
    CHECK(scanned->inputs[static_cast<std::size_t>(k)].name == frame_input_name("input", k));
    CHECK(scanned->inputs[static_cast<std::size_t>(k)].elem_type == 10);
    CHECK(scanned->inputs[static_cast<std::size_t>(k)].dims == std::vector<std::int64_t>{1, 3, 8, 12});
  }
  const auto nodes = read_onnx_graph(*split);
  REQUIRE(nodes);
  REQUIRE(nodes->nodes.size() == 3);
  CHECK(nodes->nodes[0].op_type == "Concat");
  CHECK(nodes->nodes[0].inputs == std::vector<std::string>{"input_0", "input_1", "input_2", "input_3",
                                                           "input_4", "input_5", "input_6"});
  CHECK(nodes->nodes[0].outputs == std::vector<std::string>{"input"});
  CHECK(nodes->nodes[1].op_type == "Relu");
}

TEST_CASE("A free height stays free: the seven frames share its name", "[onnx][onnx]") {
  const auto split = with_frame_inputs(model(0), "input", 7);
  REQUIRE(split);
  const auto scanned = scan_onnx(*split);
  REQUIRE(scanned);
  REQUIRE(scanned->inputs.size() == 7);
  for (const OnnxInput& input : scanned->inputs) CHECK(input.dims == std::vector<std::int64_t>{1, 3, -1, 12});
}

TEST_CASE(
    "Half size: the network reads the averaged frames, its enlarged correction is added to the middle one",
    "[onnx][onnx]") {
  const auto split = with_frame_inputs(model(0), FrameSplit{.half = true});
  REQUIRE(split);
  const auto nodes = read_onnx_graph(*split);
  REQUIRE(nodes);
  std::vector<std::string> ops;
  for (const auto& n : nodes->nodes) ops.push_back(n.op_type);
  CHECK(ops == std::vector<std::string>{"Concat", "AveragePool", "AveragePool", "Relu", "Identity", "Sub",
                                        "Resize", "Add"});
  CHECK(nodes->nodes[0].outputs == std::vector<std::string>{"kirari_frames_full"});
  CHECK(nodes->nodes[1].inputs == std::vector<std::string>{"kirari_frames_full"});
  CHECK(nodes->nodes[1].outputs == std::vector<std::string>{"input"});
  CHECK(nodes->nodes[2].inputs == std::vector<std::string>{"input_3"});
  CHECK(nodes->nodes[4].outputs == std::vector<std::string>{"kirari_frames_net_out"});  // the former output
  CHECK(nodes->nodes[5].inputs ==
        std::vector<std::string>{"kirari_frames_net_out", "kirari_frames_center_half"});
  CHECK(nodes->nodes[6].inputs ==
        std::vector<std::string>{"kirari_frames_delta_half", "", "kirari_frames_scales"});
  CHECK(nodes->nodes[7].inputs == std::vector<std::string>{"input_3", "kirari_frames_delta"});
  CHECK(nodes->nodes[7].outputs == std::vector<std::string>{"output"});
  const auto scanned = scan_onnx(*split);
  REQUIRE(scanned);
  CHECK(scanned->inputs.size() == 7);  // the scales' initializer is not an input
  CHECK(test::refusal(with_frame_inputs(model(), FrameSplit{.half = true, .center = 7})) ==
        RefusalCode::FieldOutOfRange);
  CHECK(test::refusal(with_frame_inputs(model(), FrameSplit{.half = true, .output = "y"})) ==
        RefusalCode::FieldMissing);
}

TEST_CASE("A missing or indivisible input is refused", "[onnx][onnx]") {
  CHECK(test::refusal(with_frame_inputs(model(), "x", 7)) == RefusalCode::FieldMissing);
  CHECK(test::refusal(with_frame_inputs(model(), "input", 5)) == RefusalCode::FormatUnsupported);
  CHECK(test::refusal(with_frame_inputs(model(), "input", 1)) == RefusalCode::FieldOutOfRange);
  const Bytes broken{std::byte{0x3a}, std::byte{0xff}};
  CHECK_FALSE(with_frame_inputs(broken, "input", 7));
  // Split once, it no longer has an "input" input: a second split is refused.
  const auto split = with_frame_inputs(model(), "input", 7);
  REQUIRE(split);
  CHECK(test::refusal(with_frame_inputs(*split, "input", 7)) == RefusalCode::FieldMissing);
}

}  // namespace
}  // namespace kirari::onnx
