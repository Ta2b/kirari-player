// The guards of RIFE's split against a graph that looks like it without being the same: Resize with
// antialias; and of the piece extraction against a malformed node attribute.
#include <cstddef>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "onnx/onnx_split.h"
#include "onnx/rife_split.h"
#include "rife_fake.h"
#include "support.h"

namespace kirari::onnx {
namespace {

TEST_CASE("C04-02: a Resize with antialias is refused (RIFE)", "[onnx][rife_fused]") {
  REQUIRE(analyze_rife(fake_rife(Fake{})).has_value());
  Fake filtered;
  filtered.antialias = true;
  CHECK_FALSE(analyze_rife(fake_rife(filtered)).has_value());
}

// The attribute walk looked for nested graphs without checking that the attribute itself read to its end.
TEST_CASE("A piece extraction refuses a truncated node attribute", "[onnx][rife_fused]") {
  Bytes n = node("n0", "Relu", {"x"}, {"y"});
  const Bytes truncated{std::byte{0x0a}, std::byte{0x05}, std::byte{'a'}};  // name of 5 bytes, 1 given
  delimited(n, 5, truncated);
  Bytes graph;
  delimited(graph, 1, n);
  delimited(graph, 11, value_info("x", 10, {1, 3}));
  delimited(graph, 12, value_info("y", 10, {1, 3}));
  Bytes model;
  integer(model, 1, 8);
  delimited(model, 7, graph);
  const SplitTensor in{.name = "x", .elem_type = 10, .dims = {1, 3}};
  const SplitTensor out{.name = "y", .elem_type = 10};
  CHECK(test::refusal(extract_subgraph(model, std::span(&in, 1), std::span(&out, 1), "piece")) ==
        RefusalCode::ModelUnreadable);
}

}  // namespace
}  // namespace kirari::onnx
