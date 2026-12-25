// Reading synthetic ONNX files written in the protobuf format by support.h.
#include "onnx/onnx_scan.h"

#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "support.h"

using namespace kirari::onnx;
using kirari::RefusalCode;

TEST_CASE("scan_onnx: inputs, types and dimensions, initializers excluded, then outputs", "[onnx][onnx]") {
  const std::string model =
      test::onnx({.inputs = {{.name = "input", .elem_type = 10, .dims = {1, 11, -1, -1}}},
                  .ops = {"Conv", "GridSample", "Add", "GridSample"},
                  .initializers = {"weight"},
                  .outputs = {"half0", "motion0_1"}});
  const auto summary = scan_onnx(test::as_bytes(model));
  REQUIRE(summary);
  REQUIRE(summary->inputs.size() == 1);  // the initializer declared as an input is not an input
  CHECK(summary->inputs[0].name == "input");
  CHECK(summary->inputs[0].elem_type == static_cast<int>(OnnxType::Float16));
  CHECK(summary->inputs[0].dims == std::vector<std::int64_t>{1, 11, -1, -1});
  CHECK(summary->outputs == std::vector<std::string>{"half0", "motion0_1"});
}

TEST_CASE("scan_onnx: a fully fixed input keeps its dimensions", "[onnx][onnx]") {
  const std::string model = test::onnx({.inputs = {{.elem_type = 1, .dims = {1, 3, 720, 1280}}}});
  const auto summary = scan_onnx(test::as_bytes(model));
  REQUIRE(summary);
  CHECK(summary->inputs[0].dims == std::vector<std::int64_t>{1, 3, 720, 1280});
  CHECK(summary->inputs[0].elem_type == static_cast<int>(OnnxType::Float));
}

TEST_CASE("scan_onnx: refusal of a malformed ONNX", "[onnx][onnx]") {
  const std::string model = test::onnx({});
  CHECK(test::refusal(scan_onnx(test::as_bytes(std::string_view(model).substr(0, model.size() - 3)))) ==
        RefusalCode::ModelUnreadable);
  CHECK(test::refusal(scan_onnx(test::as_bytes(""))) == RefusalCode::ModelUnreadable);
  CHECK(test::refusal(scan_onnx(test::as_bytes(test::field(1, std::uint64_t{8})))) ==
        RefusalCode::ModelUnreadable);
}
