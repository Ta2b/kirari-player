// The Convs of stride 2 whose weights stay in the registers of a group (net/conv_held_stride.h): each cut
// gives back the interpreter, whatever the size, the images and the epilogue; the shared memory counted is
// the one declared; the layers that the variant takes.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "conv_layer.h"
#include "gpu/vulkan/backend/net/conv_held_stride.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/query.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/graph.h"
#include "net_rig.h"
#include "spirv_shared.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

using vk::net::detail::HeldStrideShape;

struct Case {
  Layer layer;
  std::vector<std::uint32_t> tuning;  // owners, rounds, groups
};

HeldStrideShape shape_of(const Case& c) {
  return {.cin = static_cast<std::uint32_t>(c.layer.cin),
          .cout = static_cast<std::uint32_t>(c.layer.cout),
          .owners = c.tuning[0],
          .rounds = c.tuning[1]};
}

void check(NetRig& rig, const Case& c, bool signs) {
  const Layer& layer = c.layer;
  const kirari::lower::Graph graph = conv_layer(layer);
  const std::size_t node = tested_node(graph);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {layer.n, kLayerInputs, layer.h, layer.w}, 67)}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  vk::net::Target target = rig.target;
  target.matrix_units = target.matrix_first = target.matrix_f16_acc = false;
  target.nvidia_tiles = signs;
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  REQUIRE(vk::net::detail::held_stride_suits(graph, graph.nodes[node]));
  choices[node] = {.variant = "held_stride_f16p", .tuning = c.tuning};
  INFO(layer.cin << " → " << layer.cout << ", end " << static_cast<int>(layer.end) << ", " << layer.n << " × "
                 << layer.h << " × " << layer.w << ": " << vk::net::tuning_text(choices[node]));
  vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
  const auto got = run_program(rig, graph, std::move(program), inputs, std::chrono::seconds(120));
  REQUIRE(got.size() == want.size());
  require_close(got[0], want[0], kReducedSums, "output");
}

Layer halved(std::int64_t cin, std::int64_t cout, std::int64_t h, std::int64_t w, End end = End::Leaky,
             std::int64_t n = 1, bool leaky_input = false) {
  return {
      .cin = cin, .cout = cout, .end = end, .n = n, .h = h, .w = w, .stride = 2, .leaky_input = leaky_input};
}

// Whole strips or not, odd sizes, more groups than rows, a share of the output channels or several, an odd
// number of input channels, one that leaves invocations without a pair, each number of rounds, a residual, an
// activation read with the image.
const std::array<Case, 15> kCases{{{halved(16, 32, 24, 40), {4, 0, 3}},
                                   {halved(16, 32, 9, 21), {2, 1, 4}},
                                   {halved(28, 32, 12, 18), {4, 2, 2}},
                                   {halved(28, 48, 7, 30, End::Relu), {3, 1, 6}},
                                   {halved(28, 64, 10, 11), {8, 0, 1}},
                                   {halved(15, 96, 6, 24), {4, 1, 9}},
                                   {halved(15, 16, 6, 24), {2, 2, 2}},
                                   {halved(32, 64, 8, 34, End::Plain, 2), {4, 2, 4}},
                                   {halved(48, 96, 8, 10), {4, 1, 30}},
                                   {halved(52, 48, 9, 21, End::Residual), {2, 1, 6}},
                                   {halved(58, 64, 10, 18, End::Residual, 2), {4, 2, 4}},
                                   {halved(64, 128, 6, 9), {4, 2, 4}},
                                   {halved(96, 192, 4, 18), {2, 1, 12}},
                                   {halved(21, 32, 9, 21, End::Relu, 2, true), {4, 1, 3}},
                                   {halved(32, 32, 7, 26, End::Residual, 1, true), {2, 1, 4}}}};

}  // namespace

TEST_CASE("Held stride: the interpreter's outputs", "[vk_backend][net][conv][held_stride]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.f16_math) SKIP("no float16 compute on " << rig.context->caps().device_name);
  if (!rig.context->caps().subgroup_shuffle) SKIP("no shuffle between the invocations of a subgroup");
  std::size_t held = 0;
  for (const Case& c : kCases) {
    const HeldStrideShape shape = shape_of(c);
    if (shape.shared_bytes() > rig.target.max_shared_memory ||
        shape.lanes() > rig.target.max_workgroup_invocations)
      continue;
    check(rig, c, held++ % 2 == 1);
  }
  CHECK(held > 0);
  release_pipelines(rig);
}

TEST_CASE("Held stride: the shared memory counted is the one declared",
          "[vk_backend][net][conv][held_stride][no_device]") {
  const std::span<const std::uint32_t> words = vk::net::spirv::words("net_conv_held_stride_f16p");
  REQUIRE_FALSE(words.empty());
  for (const Case& c : kCases) {
    const HeldStrideShape s = shape_of(c);
    INFO(s.cin << " → " << s.cout << ": " << s.owners << " " << s.rounds);
    CHECK(s.whole());
    CHECK(spirv_shared_bytes(words,
                             {{10, s.cin}, {13, s.cout}, {30, s.owners}, {32, s.seats()}, {33, s.rounds}}) ==
          s.shared_bytes());
  }
}

namespace {

vk::net::Target held_card() {
  return {.f16_storage = true,
          .f16_math = true,
          .resident = true,
          .subgroup_size = 32,
          .subgroup_min = 32,
          .subgroup_max = 32,
          .max_shared_memory = 49152,
          .compute_units = 22,
          .max_workgroup_invocations = 1536};
}

}  // namespace

TEST_CASE("Held stride: one subgroup, or the fullest ones",
          "[vk_backend][net][conv][held_stride][no_device]") {
  const vk::net::Target target = held_card();
  using Cut = std::pair<std::uint32_t, std::uint32_t>;  // owners, rounds
  const auto cut = [&](std::uint32_t cin, std::uint32_t cout) {
    const HeldStrideShape s = vk::net::detail::held_stride_cut(cin, cout, target).value();
    CHECK(s.whole());
    return Cut{s.owners, s.rounds};
  };
  CHECK(cut(15, 96) == Cut{4, 1});
  CHECK(cut(28, 48) == Cut{2, 1});
  CHECK(cut(48, 48) == Cut{6, 1});
  CHECK(cut(48, 96) == Cut{4, 1});
  CHECK(cut(64, 48) == Cut{3, 2});
  CHECK(cut(64, 128) == Cut{4, 2});
  CHECK(cut(96, 192) == Cut{2, 2});
}

TEST_CASE("Held stride: the layers that it takes", "[vk_backend][net][conv][held_stride][no_device]") {
  vk::net::Target target = held_card();
  const auto offered = [&](const Layer& layer) {
    const kirari::lower::Graph graph = conv_layer(layer);
    const std::vector<vk::net::KernelChoice> options =
        require_value(vk::net::candidates(graph, tested_node(graph), target));
    return std::ranges::contains(options, "held_stride_f16p", &vk::net::KernelChoice::variant);
  };
  CHECK(offered(halved(28, 48, 64, 64)));
  CHECK(offered(halved(96, 192, 64, 64, End::Plain)));
  CHECK(offered(halved(52, 48, 64, 64, End::Residual)));
  Layer other = halved(32, 32, 64, 64);
  other.stride = 1;
  CHECK_FALSE(offered(other));
  other = halved(32, 32, 64, 64);
  other.kh = other.kw = 1;
  CHECK_FALSE(offered(other));
  CHECK_FALSE(offered(halved(32, 32, 64, 64, End::PRelu)));
  target.resident = false;
  CHECK_FALSE(offered(halved(28, 48, 64, 64)));
}
