// Reading synthetic ONNX files written in the protobuf format by support.h.
#include "onnx/onnx_scan.h"

#include <catch2/catch_test_macros.hpp>

#include "support.h"

using namespace kirari::onnx;
using kirari::RefusalCode;

TEST_CASE("scan_onnx: inputs, types and dimensions, initializers excluded", "[onnx][onnx]") {
  const std::string model =
      test::onnx({.inputs = {{.name = "input", .elem_type = 10, .dims = {1, 11, -1, -1}}},
                  .ops = {"Conv", "GridSample", "Add", "GridSample"},
                  .initializers = {"weight"}});
  const auto summary = scan_onnx(test::as_bytes(model));
  REQUIRE(summary);
  REQUIRE(summary->inputs.size() == 1);  // the initializer declared as an input is not an input
  CHECK(summary->inputs[0].name == "input");
  CHECK(summary->inputs[0].elem_type == static_cast<int>(OnnxType::Float16));
  CHECK(summary->inputs[0].dims == std::vector<std::int64_t>{1, 11, -1, -1});
}

TEST_CASE("scan_onnx: a fully fixed input keeps its dimensions", "[onnx][onnx]") {
  const std::string model = test::onnx({.inputs = {{.elem_type = 1, .dims = {1, 3, 720, 1280}}}});
  const auto summary = scan_onnx(test::as_bytes(model));
  REQUIRE(summary);
  CHECK(summary->inputs[0].dims == std::vector<std::int64_t>{1, 3, 720, 1280});
  CHECK(summary->inputs[0].elem_type == static_cast<int>(OnnxType::Float));
}

TEST_CASE("onnx_external_locations: sorted, deduplicated", "[onnx][onnx]") {
  const std::string model = test::onnx({.external = {"weights/b.bin", "a.bin", "weights/b.bin"}});
  const auto locations = onnx_external_locations(test::as_bytes(model));
  REQUIRE(locations);
  CHECK(*locations == std::vector<std::string>{"a.bin", "weights/b.bin"});
}

TEST_CASE("onnx_external_locations: weights of an attribute subgraph", "[onnx][onnx]") {
  // NodeProto.attribute (5) → AttributeProto.g (6) → GraphProto.initializer (5).
  const std::string subgraph = test::field(5, test::initializer("w", "branch.bin"));
  const std::string node = test::field(4, std::string_view("If")) + test::field(5, test::field(6, subgraph));
  const std::string model = test::field(7, test::field(1, node));
  const auto locations = onnx_external_locations(test::as_bytes(model));
  REQUIRE(locations);
  CHECK(*locations == std::vector<std::string>{"branch.bin"});
}

TEST_CASE("scan_onnx: refusal of a malformed ONNX", "[onnx][onnx]") {
  const std::string model = test::onnx({});
  CHECK(test::refusal(scan_onnx(test::as_bytes(std::string_view(model).substr(0, model.size() - 3)))) ==
        RefusalCode::ModelUnreadable);
  CHECK(test::refusal(scan_onnx(test::as_bytes(""))) == RefusalCode::ModelUnreadable);
  CHECK(test::refusal(scan_onnx(test::as_bytes(test::field(1, std::uint64_t{8})))) ==
        RefusalCode::ModelUnreadable);
  // data_location = EXTERNAL without a location.
  const std::string no_location = test::field(
      7, test::field(5, test::field(8, std::string_view("w")) + test::field(14, std::uint64_t{1})));
  CHECK(test::refusal(scan_onnx(test::as_bytes(no_location))) == RefusalCode::ModelUnreadable);
}

// Under Windows, a location that is not UTF-8 threw an uncaught exception.
TEST_CASE("onnx_external_locations: a location that is not UTF-8 is refused", "[onnx][onnx]") {
  const std::string model = test::onnx({.external = {"\xff"}});
  CHECK(test::refusal(onnx_external_locations(test::as_bytes(model))) == RefusalCode::ModelUnreadable);
  CHECK(test::refusal(scan_onnx(test::as_bytes(model))) == RefusalCode::ModelUnreadable);
}

// The guard of onnx_scan.h ("stays under the model's folder") was computed for no tensor location.
TEST_CASE("onnx_external_locations: a location outside the model's folder is refused", "[onnx][onnx]") {
  for (const char* escaping : {"../w.bin", "/etc/passwd", "C:w.bin", "weights\\w.bin"}) {
    const std::string model = test::onnx({.external = {escaping}});
    CHECK(test::refusal(onnx_external_locations(test::as_bytes(model))) == RefusalCode::ModelUnreadable);
    CHECK(test::refusal(scan_onnx(test::as_bytes(model))) == RefusalCode::ModelUnreadable);
  }
}

TEST_CASE("is_safe_location: a weight stays under the model's folder", "[onnx][onnx]") {
  CHECK(is_safe_location("weights/a.bin"));
  CHECK(is_safe_location("a.bin"));
  CHECK_FALSE(is_safe_location(""));
  CHECK_FALSE(is_safe_location("/etc/passwd"));
  CHECK_FALSE(is_safe_location("../neighbour.bin"));
  CHECK_FALSE(is_safe_location("weights/../../neighbour.bin"));
  CHECK_FALSE(is_safe_location("C:weights.bin"));
  CHECK_FALSE(is_safe_location("weights\\a.bin"));
  CHECK_FALSE(is_safe_location("\xff.bin"));  // not UTF-8: refused, never an exception
  // Names Windows reads differently: refused everywhere, the same model must be refused on all systems.
  for (const char* hostile : {"CON", "con", "NUL.bin", "weights/aux.txt", "COM1", "lpt9.dat",
                              "weights./a.bin", "a.bin.", "a.bin ", "weights /a.bin"}) {
    CAPTURE(hostile);
    CHECK_FALSE(is_safe_location(hostile));
  }
  CHECK(is_safe_location("console.bin"));  // neither CON nor COM<digit>: the whole name counts
  CHECK(is_safe_location("com10.bin"));
  CHECK(is_safe_location("com0.bin"));
}

TEST_CASE("C04-03: a location that Windows cannot open is refused everywhere", "[onnx][onnx]") {
  for (const char* hostile :
       {"weights?.bin", "a|b.bin", "a<b>.bin", "tab\t.bin", "a*.bin", "a\"b.bin", "CON .bin", "CONIN$",
        "conout$.bin", "COM\xC2\xB9.bin", "lpt\xC2\xB3", "x/COM\xC2\xB2"}) {
    CAPTURE(hostile);
    CHECK_FALSE(is_safe_location(hostile));
  }
  CHECK(
      is_safe_location("com\xC2\xB9"
                       "0.bin"));  // COM¹0 is not a device
  CHECK(is_safe_location("weights-1.bin"));
}
