// The guards of RIFE's split against a graph that looks like it without being the same: Resize with
// antialias, a Cast that reads itself; and of the piece extraction against a malformed node attribute.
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

// The decoder accepts a cycle: going up through the Casts in front of a block has an end anyway.
TEST_CASE("RIFE split: a Cast that reads itself is refused, not followed forever", "[onnx][rife_fused]") {
  Fake looped;
  looped.looped_cast = true;
  CHECK(test::refusal(analyze_rife(fake_rife(looped))) == RefusalCode::ModelMismatch);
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

// The packed dims of an initializer were read up to the field's size, one value per byte: 1 MiB of dims held
// 8 MiB, 256 MiB held 2 GiB, before any refusal. They are bounded by the rank now.
TEST_CASE("A piece extraction refuses a tensor whose packed dims exceed the rank cap", "[onnx][rife_fused]") {
  const auto model_with = [](const Bytes& dims_field) {
    Bytes w;
    w.insert(w.end(), dims_field.begin(), dims_field.end());
    integer(w, 2, 1);
    delimited(w, 8, text("w"));
    delimited(w, 9, Bytes(4));
    Bytes graph;
    delimited(graph, 1, node("n0", "Mul", {"x", "w"}, {"y"}));
    delimited(graph, 5, w);
    delimited(graph, 11, value_info("x", 1, {1, 3}));
    delimited(graph, 12, value_info("y", 1, {1, 3}));
    Bytes model;
    integer(model, 1, 8);
    delimited(model, 7, graph);
    return model;
  };
  const SplitTensor in{.name = "x", .elem_type = 1, .dims = {1, 3}};
  const SplitTensor out{.name = "y", .elem_type = 1};
  const auto packed = [](std::size_t count) {
    Bytes field;
    delimited(field, 1, Bytes(count, std::byte{0x01}));
    return field;
  };
  CHECK(extract_subgraph(model_with(packed(1)), std::span(&in, 1), std::span(&out, 1), "piece").has_value());
  CHECK(test::refusal(extract_subgraph(model_with(packed(std::size_t{1} << 20U)), std::span(&in, 1),
                                       std::span(&out, 1), "piece")) == RefusalCode::ModelUnreadable);
  // Unpacked, one field per dimension: the same cap.
  Bytes nine;
  for (int k = 0; k < 9; ++k) integer(nine, 1, 1);
  CHECK(test::refusal(extract_subgraph(model_with(nine), std::span(&in, 1), std::span(&out, 1), "piece")) ==
        RefusalCode::ModelUnreadable);
}

}  // namespace
}  // namespace kirari::onnx
