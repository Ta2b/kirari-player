// The splits and the Vulkan lowering read a model through the same decoder (lower/onnx_model.h): a file one
// accepts and the other refuses would be split, then fail far from the cause, or the reverse.
#include <cstdint>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "lower/onnx_model.h"
#include "onnx/onnx_scan.h"
#include "onnx/onnx_split.h"
#include "support.h"

namespace kirari::onnx {
namespace {

using test::field;

// A Relu model whose initializer w is the given TensorProto.
std::string model_with(const std::string& tensor, const std::string& input_dims) {
  const std::string type = field(1, std::uint64_t{1}) + field(2, input_dims);
  std::string graph = field(1, field(1, std::string_view("x")) + field(2, std::string_view("y")) +
                                   field(4, std::string_view("Relu")));
  graph += field(5, tensor);
  graph += field(11, field(1, std::string_view("x")) + field(2, field(1, type)));
  graph += field(12, field(1, std::string_view("y")) + field(2, field(1, type)));
  return field(1, std::uint64_t{8}) + field(7, graph);
}

std::string dim(std::uint64_t value) {
  return field(1, field(1, value));
}

const std::string kPlainTensor = field(1, std::uint64_t{1}) + field(2, std::uint64_t{1}) +
                                 field(8, std::string_view("w")) + field(9, std::string_view("\0\0\0\0", 4));

}  // namespace

TEST_CASE("One decoder: a sound model reads the same way for the split and the lowering", "[onnx]") {
  const std::string model = model_with(kPlainTensor, dim(1) + dim(4));
  const auto bytes = test::as_bytes(model);
  REQUIRE(lower::onnx::read_onnx(bytes).has_value());
  const auto graph = read_onnx_graph(bytes);
  REQUIRE(graph);
  CHECK(graph->nodes.size() == 1);
  CHECK(graph->constants.at("w") == std::vector<double>{0.0});
  const auto summary = scan_onnx(bytes);
  REQUIRE(summary);
  REQUIRE(summary->inputs.size() == 1);
  CHECK(summary->inputs[0].dims == std::vector<std::int64_t>{1, 4});
}

TEST_CASE("One decoder: external weights with raw_data are refused by both (F62-04)", "[onnx]") {
  // data_location = EXTERNAL, and raw_data present: the split's own decoder took the tensor and only raised a
  // flag, the lowering refused the file.
  const std::string tensor = kPlainTensor + field(14, std::uint64_t{1});
  const std::string model = model_with(tensor, dim(1) + dim(4));
  const auto bytes = test::as_bytes(model);
  const auto lowered = lower::onnx::read_onnx(bytes);
  REQUIRE_FALSE(lowered);
  CHECK(lowered.error().code == RefusalCode::OnnxExternalData);
  CHECK(test::refusal(read_onnx_graph(bytes)) == RefusalCode::ModelMismatch);
}

TEST_CASE("One decoder: weights in another file are refused by both, wherever that file is", "[onnx]") {
  for (const char* location : {"weights/a.bin", "../a.bin", "/etc/passwd", "\xff"}) {
    const std::string model = test::onnx({.external = {location}});
    const auto bytes = test::as_bytes(model);
    const auto lowered = lower::onnx::read_onnx(bytes);
    REQUIRE_FALSE(lowered);
    CHECK(lowered.error().code == RefusalCode::OnnxExternalData);
    CHECK(test::refusal(read_onnx_graph(bytes)) == RefusalCode::ModelMismatch);
  }
}

TEST_CASE("One decoder: an input dimension the lowering refuses is refused by the scan (F62-04)", "[onnx]") {
  // dim_value = -5: the scan's own decoder read it as a free dimension.
  const std::string model =
      model_with(kPlainTensor, dim(1) + field(1, field(1, static_cast<std::uint64_t>(-5))));
  const auto bytes = test::as_bytes(model);
  REQUIRE_FALSE(lower::onnx::read_onnx(bytes));
  CHECK(test::refusal(scan_onnx(bytes)) == RefusalCode::ModelUnreadable);
  CHECK(test::refusal(read_onnx_graph(bytes)) == RefusalCode::ModelUnreadable);
}

}  // namespace kirari::onnx
