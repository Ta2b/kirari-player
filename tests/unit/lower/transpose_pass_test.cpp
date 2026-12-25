// Transpose rewrites: ConvTranspose as Conv then DepthToSpace (transposes_as_convs), canceled by a
// SpaceToDepth that follows it (cancel_space_pairs), grid Transpose folded into GridSample; same interpreter
// outputs.
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "lower/passes.h"
#include "test_util.h"

using namespace kirari::lower;
using namespace kirari::lower::test;

namespace {

// x [1, 8, 5, 6] → ConvTranspose (8 → cout, kernel k, stride s, pads: top, left, bottom, right) → optional
// DepthToSpace.
ModelBuilder transpose_model(std::int64_t cout, std::int64_t k, std::int64_t s,
                             const std::vector<std::int64_t>& pads, const std::string& shuffle_mode) {
  ModelBuilder m(17);
  m.input("x", {1, 8, 5, 6})
      .weight("w", {8, cout, k, k}, sequence(static_cast<std::size_t>(8 * cout * k * k), -0.5F, 0.5F, 41))
      .weight("b", {cout}, sequence(static_cast<std::size_t>(cout), -0.2F, 0.2F, 42));
  m.node("ConvTranspose", {"x", "w", "b"}, {shuffle_mode.empty() ? "y" : "t"},
         {attr_ints("strides", {s, s}), attr_ints("pads", pads)});
  if (!shuffle_mode.empty()) {
    m.node("DepthToSpace", {"t"}, {"y"}, {attr_int("blocksize", 2), attr_string("mode", shuffle_mode)});
  }
  m.output("y");
  return m;
}

ModelBuilder transpose_model(std::int64_t cout, std::int64_t k, std::int64_t s, std::int64_t pad,
                             const std::string& shuffle_mode) {
  return transpose_model(cout, k, s, {pad, pad, pad, pad}, shuffle_mode);
}

PassStats check(const ModelBuilder& model, std::int64_t max_channels, Graph& after, bool phases = false,
                std::int64_t min_pixels = 0, std::int64_t whole_channels = 0) {
  const Graph before = build(model);
  after = before;
  auto stats = optimize(after, {.transpose_conv_channels = max_channels,
                                .transpose_phases = phases,
                                .transpose_phases_min_pixels = min_pixels,
                                .transpose_whole_channels = whole_channels});
  if (!stats) FAIL("refusal " << kirari::name(stats.error().code) << ": " << stats.error().detail);
  const std::vector<NamedValue> inputs{{.name = "x", .value = random_floats({1, 8, 5, 6}, 43)}};
  const std::vector<NamedValue> expected = execute(before, inputs);
  const std::vector<NamedValue> got = execute(after, inputs);
  REQUIRE(got.size() == 1);
  REQUIRE(got[0].value.dims == expected[0].value.dims);
  CHECK(max_abs_diff(got[0].value.f, expected[0].value.f) < 1e-5F);
  return *stats;
}

}  // namespace

TEST_CASE("4 × 4 stride 2 ConvTranspose: 3 × 3 Conv per phase, DepthToSpace fused", "[lower][passes]") {
  Graph after;
  const PassStats stats = check(transpose_model(3, 4, 2, 1, ""), 256, after);
  CHECK(stats.transposes == 1);
  CHECK(stats.spaces == 1);
  CHECK(count_ops(after, OpKind::ConvTranspose) == 0);
  CHECK(count_ops(after, OpKind::Conv) == 1);
  CHECK(count_ops(after, OpKind::DepthToSpace) == 0);
  const auto& conv = std::get<ConvAttrs>(after.nodes[0].attrs);
  CHECK(conv.kernel == Pair{3, 3});
  CHECK(conv.epilogue.space == 2);
  const Dims& out = after.tensors[after.nodes[0].outputs[0]].dims;
  CHECK(out == Dims{1, 3, 10, 12});
  CHECK(conv_result_dims(out, conv.epilogue) == Dims{1, 12, 5, 6});
}

TEST_CASE("ConvTranspose followed by a pixel_shuffle: a single block-4 rearrangement, fused",
          "[lower][passes]") {
  for (const std::string mode : {"CRD", "DCR"}) {
    Graph after;
    const PassStats stats = check(transpose_model(8, 4, 2, 1, mode), 256, after);
    CHECK(stats.transposes == 1);
    CHECK(count_ops(after, OpKind::DepthToSpace) == 0);
    REQUIRE(count_ops(after, OpKind::Conv) == 1);
    for (const Node& node : after.nodes) {
      if (node.op == OpKind::Conv) CHECK(std::get<ConvAttrs>(node.attrs).epilogue.space == 4);
    }
  }
}

TEST_CASE("2 × 2 stride 2 ConvTranspose: 1 × 1 Conv", "[lower][passes]") {
  Graph after;
  const PassStats stats = check(transpose_model(4, 2, 2, 0, ""), 256, after);
  CHECK(stats.transposes == 1);
  CHECK(std::get<ConvAttrs>(after.nodes[0].attrs).kernel == Pair{1, 1});
}

// Unequal pads at the start and the end, and from one axis to the other (kernel 3, stride 2: the output stays
// double if both pads of an axis are 1): each phase takes its start pad, not its end pad.
TEST_CASE("3 × 3 stride 2 ConvTranspose with unequal pads: same outputs", "[lower][passes]") {
  for (const std::vector<std::int64_t>& pads : {std::vector<std::int64_t>{1, 0, 0, 1}, {0, 1, 1, 0}}) {
    CAPTURE(pads);
    Graph after;
    CHECK(check(transpose_model(3, 3, 2, pads, ""), 256, after).transposes == 1);
    CHECK(count_ops(after, OpKind::ConvTranspose) == 0);
  }
}

// One 2 × 2 Conv per phase instead of the 3 × 3 Conv with zero taps (4 useful out of 9), when each phase
// fills its tiles of 16 channels (32 channels: 16 taps × 2 tiles against 9 × 8).
TEST_CASE("4 × 4 stride 2 ConvTranspose: one Conv without zeros per phase", "[lower][passes]") {
  for (const std::string mode : {"", "DCR", "CRD"}) {
    INFO("pixel_shuffle " << mode);
    Graph after;
    const PassStats stats = check(transpose_model(32, 4, 2, 1, mode), 256, after, true);
    CHECK(stats.transposes == 1);
    CHECK(count_ops(after, OpKind::Conv) == 4);
    CHECK(count_ops(after, OpKind::Concat) == 1);
    for (const Node& node : after.nodes) {
      if (node.op == OpKind::Conv) CHECK(std::get<ConvAttrs>(node.attrs).kernel == Pair{2, 2});
    }
  }
  // Input of 5 × 6 pixels below the pixel threshold (without matrices): the single Conv, without phases.
  Graph small;
  CHECK(check(transpose_model(32, 4, 2, 1, ""), 256, small, true, 31).transposes == 1);
  CHECK(count_ops(small, OpKind::Conv) == 1);
  CHECK(count_ops(small, OpKind::Concat) == 0);
  // Stride-2 2 × 2 kernel: one tap per phase, as many as the single 1 × 1 Conv; it is kept.
  Graph after;
  CHECK(check(transpose_model(8, 2, 2, 0, ""), 256, after, true).transposes == 1);
  CHECK(count_ops(after, OpKind::Conv) == 1);
}

// Between multiples of the channels of the relay's kernels (net/conv_relay.h), the single Conv for them, even
// past the channels of the other rewrites; elsewhere, and for a stride of its own, as without it.
TEST_CASE("4 × 4 stride 2 ConvTranspose between multiples of the channels asked: a single Conv",
          "[lower][passes]") {
  Graph after;
  CHECK(check(transpose_model(16, 4, 2, 1, ""), 32, after, true, 0, 8).transposes == 1);
  REQUIRE(count_ops(after, OpKind::Conv) == 1);
  CHECK(count_ops(after, OpKind::Concat) == 0);
  CHECK(count_ops(after, OpKind::DepthToSpace) == 0);
  const auto& conv = std::get<ConvAttrs>(after.nodes[0].attrs);
  CHECK(conv.kernel == Pair{3, 3});
  CHECK(conv.epilogue.space == 2);
  // Outputs, then inputs, that are no multiple: one Conv per phase.
  for (const auto& [cout, channels] : {std::pair<std::int64_t, std::int64_t>{36, 8}, {32, 16}}) {
    INFO(cout << " outputs, multiples of " << channels);
    Graph phases;
    CHECK(check(transpose_model(cout, 4, 2, 1, ""), 256, phases, true, 0, channels).transposes == 1);
    CHECK(count_ops(phases, OpKind::Conv) == 4);
  }
  Graph kept;
  CHECK(check(transpose_model(16, 2, 2, 0, ""), 32, kept, true, 0, 8).transposes == 0);
}

// Few channels per phase (RIFE's encoder: 4): each phase would take an almost empty tile of 16 (16 taps × 1
// tile against 9 × 1); the single 3 × 3 Conv is kept, DepthToSpace fused.
TEST_CASE("4 × 4 stride 2 ConvTranspose, 4 channels: the single Conv despite the phases", "[lower][passes]") {
  for (const std::int64_t cout : {4, 8}) {
    INFO(cout << " channels");
    Graph after;
    const PassStats stats = check(transpose_model(cout, 4, 2, 1, ""), 256, after, true);
    CHECK(stats.transposes == 1);
    CHECK(count_ops(after, OpKind::Concat) == 0);
    CHECK(count_ops(after, OpKind::DepthToSpace) == 0);
    REQUIRE(count_ops(after, OpKind::Conv) == 1);
    CHECK(std::get<ConvAttrs>(after.nodes[0].attrs).kernel == Pair{3, 3});
  }
}

// The output of a fused RIFE block under Vulkan (net/head_split.h, output_by_phase): the ConvTranspose
// followed by a SpaceToDepth of block 2 writes its phases as they are, the DepthToSpace of its rewrite and
// the SpaceToDepth cancel out (cancel_space_pairs); the output, declared as Nhwc16, receives the phases in
// place.
TEST_CASE("ConvTranspose then SpaceToDepth: the phases written as they are", "[lower][passes]") {
  ModelBuilder m(17);
  m.input("x", {1, 8, 5, 6})
      .weight("w", {8, 32, 4, 4}, sequence(std::size_t{8 * 32 * 16}, -0.5F, 0.5F, 41))
      .weight("b", {32}, sequence(32, -0.2F, 0.2F, 42));
  m.node("ConvTranspose", {"x", "w", "b"}, {"t"},
         {attr_ints("strides", {2, 2}), attr_ints("pads", {1, 1, 1, 1})});
  m.node("SpaceToDepth", {"t"}, {"y"}, {attr_int("blocksize", 2)});
  m.output("y");
  const Graph before = build(m);
  const std::vector<NamedValue> inputs{{.name = "x", .value = random_floats({1, 8, 5, 6}, 43)}};
  const std::vector<NamedValue> expected = execute(before, inputs);
  for (const bool phases : {false, true}) {
    INFO((phases ? "one Conv per phase" : "single Conv"));
    Graph after = before;
    const auto stats = optimize(
        after, {.transpose_conv_channels = 256, .transpose_phases = phases, .output_nhwc_external = true});
    REQUIRE(stats.has_value());
    CHECK(stats->space_pairs == 1);
    CHECK(count_ops(after, OpKind::DepthToSpace) == 0);
    CHECK(count_ops(after, OpKind::SpaceToDepth) == 0);
    CHECK(count_ops(after, OpKind::Conv) == (phases ? 4 : 1));
    CHECK(count_ops(after, OpKind::Concat) == (phases ? 1 : 0));
    const Tensor& y = after.tensors[after.outputs.front()];
    CHECK(y.name == "y");
    CHECK(y.dims == Dims{1, 128, 5, 6});
    CHECK(y.layout == Layout::Nhwc16);
    const std::vector<NamedValue> got = execute(after, inputs);
    REQUIRE(got.size() == 1);
    CHECK(max_abs_diff(got[0].value.f, expected[0].value.f) < 1e-5F);
  }
  // Without the declaration, the output stays in planes.
  Graph plain = before;
  REQUIRE(optimize(plain, {.transpose_conv_channels = 256, .transpose_phases = true}).has_value());
  CHECK(plain.tensors[plain.outputs.front()].layout == Layout::Nchw);
}

TEST_CASE("ConvTranspose kept: too many channels, or pass turned off", "[lower][passes]") {
  Graph after;
  CHECK(check(transpose_model(8, 4, 2, 1, ""), 16, after).transposes == 0);
  CHECK(count_ops(after, OpKind::ConvTranspose) == 1);
  CHECK(check(transpose_model(8, 4, 2, 1, ""), 0, after).transposes == 0);
}

TEST_CASE("GridSample: the Transpose of its grid folded, same outputs", "[lower][passes]") {
  ModelBuilder m(17);
  m.input("x", {1, 3, 4, 5}).input("flow", {1, 2, 4, 5});
  m.node("Transpose", {"flow"}, {"grid"}, {attr_ints("perm", {0, 2, 3, 1})})
      .node("GridSample", {"x", "grid"}, {"y"},
            {attr_int("align_corners", 1), attr_string("padding_mode", "border")})
      .output("y");
  const Graph before = build(m);
  Graph after = before;
  auto stats = optimize(after);
  REQUIRE(stats);
  CHECK(stats->grid_transposes == 1);
  CHECK(count_ops(after, OpKind::Transpose) == 0);
  const std::vector<NamedValue> inputs{
      {.name = "x", .value = random_floats({1, 3, 4, 5}, 44)},
      {.name = "flow", .value = random_floats({1, 2, 4, 5}, 45, -1.2F, 1.2F)}};
  const std::vector<NamedValue> expected = execute(before, inputs);
  const std::vector<NamedValue> got = execute(after, inputs);
  REQUIRE(got.size() == 1);
  CHECK(max_abs_diff(got[0].value.f, expected[0].value.f) < 1e-6F);
}
