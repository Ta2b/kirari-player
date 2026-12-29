// The Winograd Convs whose weights stay in the registers of a group, on packed halves or on floats
// (net/conv_held_wino.h): each cut gives back the interpreter, whatever the size, the images and the
// epilogue; the shared memory counted is the one declared; the cut of each width on the cards without
// cooperative matrices.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "conv_layer.h"
#include "gpu/vulkan/backend/net/conv_held_wino.h"
#include "gpu/vulkan/backend/net/conv_resident_wino.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/query.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/graph.h"
#include "net_rig.h"
#include "spirv_shared.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

using vk::net::detail::HeldWinoShape;

struct Case {
  Layer layer;
  std::vector<std::uint32_t> tuning;  // outs, parts, across, pairs, run, groups, slots
};

HeldWinoShape shape_of(const Case& c, bool floats = false) {
  return {.cin = static_cast<std::uint32_t>(c.layer.cin),
          .cout = static_cast<std::uint32_t>(c.layer.cout),
          .outs = c.tuning[0],
          .parts = c.tuning[1],
          .across = c.tuning[2],
          .pairs = c.tuning[3],
          .run = c.tuning[4],
          .floats = floats,
          .slots = c.tuning.size() == 7 ? c.tuning[6] : 2};
}

void check(NetRig& rig, const Case& c, bool signs, bool floats) {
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
  choices[node] = {.variant = floats ? "held_wino_float" : "held_wino_f16p", .tuning = c.tuning};
  INFO(layer.cin << " → " << layer.cout << ", end " << static_cast<int>(layer.end) << ", " << layer.n << " × "
                 << layer.h << " × " << layer.w << ": " << vk::net::tuning_text(choices[node]));
  vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
  const auto got = run_program(rig, graph, std::move(program), inputs, std::chrono::seconds(120));
  REQUIRE(got.size() == want.size());
  require_close(got[0], want[0], floats ? kFp16 : kReducedSums, "output");
}

// One strip or several, whole or not, an odd number of rows, more groups than units, a share of the output
// channels or several, their inputs in one part or in several, an activation read with the image; two units
// in shared memory, or one.
const std::array<Case, 23> kCases{
    {{{.cin = 32, .cout = 32, .end = End::Same, .h = 9, .w = 70}, {4, 1, 3, 2, 4, 3}},
     {{.cin = 32, .cout = 32, .end = End::Same, .h = 8, .w = 60}, {2, 1, 2, 1, 4, 5}},
     {{.cin = 64, .cout = 64, .end = End::Same, .h = 11, .w = 31}, {4, 2, 2, 2, 4, 2}},
     {{.cin = 64, .cout = 64, .end = End::Same, .h = 6, .w = 30}, {4, 1, 3, 1, 8, 4}},
     {{.cin = 96, .cout = 96, .end = End::Same, .h = 5, .w = 40}, {4, 1, 2, 1, 6, 1}},
     {{.cin = 48, .cout = 48, .end = End::Leaky, .h = 7, .w = 29}, {3, 1, 2, 1, 6, 9}},
     {{.cin = 48, .cout = 48, .end = End::Same, .h = 9, .w = 37}, {6, 2, 2, 3, 4, 3}},
     {{.cin = 48, .cout = 16, .end = End::Relu, .n = 2, .h = 7, .w = 33}, {2, 1, 2, 1, 4, 3}},
     {{.cin = 16, .cout = 32, .end = End::Plain, .h = 4, .w = 90}, {4, 1, 2, 1, 2, 2}},
     {{.cin = 32, .cout = 32, .end = End::Residual, .h = 10, .w = 45}, {2, 1, 1, 1, 4, 2}},
     {{.cin = 96, .cout = 96, .end = End::Same, .n = 2, .h = 1, .w = 3}, {2, 2, 1, 1, 6, 3}},
     {{.cin = 128, .cout = 128, .end = End::Same, .h = 6, .w = 31}, {2, 2, 1, 1, 4, 1}},
     {{.cin = 192, .cout = 192, .end = End::Same, .h = 4, .w = 9}, {2, 2, 1, 1, 6, 5}},
     {{.cin = 32, .cout = 32, .end = End::Same, .h = 9, .w = 40, .leaky_input = true}, {2, 1, 2, 1, 4, 3}},
     {{.cin = 48, .cout = 48, .end = End::Leaky, .h = 7, .w = 29, .leaky_input = true}, {3, 1, 2, 1, 6, 9}},
     {{.cin = 16, .cout = 4, .end = End::SpaceDcr, .h = 9, .w = 37}, {0, 2, 4, 1, 4, 3}},
     {{.cin = 16, .cout = 4, .end = End::SpaceCrd, .n = 2, .h = 6, .w = 34}, {0, 1, 2, 1, 4, 5}},
     {{.cin = 32, .cout = 4, .end = End::SpaceDcr, .h = 8, .w = 48}, {0, 2, 3, 1, 4, 2}},
     {{.cin = 32, .cout = 32, .end = End::Same, .h = 9, .w = 70}, {4, 1, 3, 2, 4, 3, 1}},
     {{.cin = 96, .cout = 96, .end = End::Same, .h = 5, .w = 40}, {2, 2, 2, 1, 6, 2, 1}},
     {{.cin = 48, .cout = 48, .end = End::Leaky, .n = 2, .h = 7, .w = 29}, {3, 1, 2, 1, 6, 9, 1}},
     {{.cin = 128, .cout = 128, .end = End::Residual, .h = 6, .w = 31}, {1, 4, 3, 1, 4, 1, 1}},
     {{.cin = 192, .cout = 192, .end = End::Same, .h = 3, .w = 9}, {1, 4, 1, 1, 6, 5, 1}}}};

}  // namespace

TEST_CASE("Held Winograd: the interpreter's outputs", "[vk_backend][net][conv][held_wino]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const bool floats = GENERATE(false, true);
  if (!floats && !rig.target.f16_math) SKIP("no float16 compute on " << rig.context->caps().device_name);
  std::size_t held = 0;
  for (const Case& c : kCases) {
    const HeldWinoShape shape = shape_of(c, floats);
    if (shape.shared_bytes() > rig.target.max_shared_memory ||
        shape.lanes() > rig.target.max_workgroup_invocations)
      continue;
    check(rig, c, held++ % 2 == 1, floats);
  }
  CHECK(held > 0);
  release_pipelines(rig);
}

TEST_CASE("Held Winograd: the shared memory counted is the one declared",
          "[vk_backend][net][conv][held_wino][no_device]") {
  const bool floats = GENERATE(false, true);
  const std::span<const std::uint32_t> words =
      vk::net::spirv::words(floats ? "net_conv_held_wino_f16" : "net_conv_held_wino_f16p");
  REQUIRE_FALSE(words.empty());
  for (const Case& c : kCases) {
    const HeldWinoShape s = shape_of(c, floats);
    INFO(s.cin << " → " << s.cout << ": " << s.outs << " " << s.parts << " " << s.across << " " << s.pairs);
    CHECK(s.whole());
    CHECK(spirv_shared_bytes(words, {{10, s.cin},
                                     {13, s.cout},
                                     {30, s.outs},
                                     {32, s.parts},
                                     {33, s.across},
                                     {35, s.pairs},
                                     {39, s.slots}}) == s.shared_bytes());
  }
}

TEST_CASE("Held Winograd: the cut of each width", "[vk_backend][net][conv][held_wino][no_device]") {
  vk::net::Target target{.f16_storage = true,
                         .f16_math = true,
                         .resident = true,
                         .subgroup_size = 32,
                         .subgroup_min = 32,
                         .subgroup_max = 32,
                         .max_shared_memory = 49152,
                         .compute_units = 22,
                         .max_workgroup_invocations = 1536};
  const auto cut = [&](std::int64_t channels, End end = End::Same, std::int64_t outputs = 0) {
    const kirari::lower::Graph graph = conv_layer(
        {.cin = channels, .cout = outputs == 0 ? channels : outputs, .end = end, .h = 68, .w = 120});
    std::vector<vk::net::KernelChoice> options =
        require_value(vk::net::candidates(graph, tested_node(graph), target));
    const std::string_view variant = target.resident ? "held_wino_f16p" : "held_wino_float";
    const auto held = std::ranges::find(options, variant, &vk::net::KernelChoice::variant);
    return held == options.end() ? std::vector<std::uint32_t>{} : held->tuning;
  };
  using Cut = std::vector<std::uint32_t>;
  CHECK(cut(192) == Cut{2, 2, 2, 1, 6, 22});
  CHECK(cut(128) == Cut{2, 2, 3, 1, 4, 22});
  CHECK(cut(96) == Cut{4, 1, 3, 1, 6, 22});
  CHECK(cut(64) == Cut{4, 1, 4, 1, 4, 22});
  CHECK(cut(48) == Cut{6, 2, 3, 3, 4, 22});
  CHECK(cut(32) == Cut{4, 1, 4, 2, 4, 44});
  // Neither a slope per channel nor a fused DepthToSpace.
  CHECK(cut(64, End::PRelu).empty());
  CHECK(cut(64, End::SpaceDcr).empty());
  // Four channels at the end, the phases of a larger image.
  CHECK(cut(16, End::SpaceDcr, 4) == Cut{0, 2, 4, 1, 4, 88});
  // AMD's driver on Windows has 32 KB of shared memory, a card that does not count its units takes 32 of
  // them.
  target.max_shared_memory = 32768;
  target.compute_units = 0;
  CHECK(cut(192) == Cut{2, 2, 2, 1, 6, 32, 1});
  CHECK(cut(128) == Cut{2, 2, 2, 1, 4, 32});
  // Not in small groups, nor on a card that is not offered the weights kept in registers.
  target.max_workgroup_invocations = 256;
  CHECK(cut(96).empty());
  target.max_workgroup_invocations = 1024;
  target.resident = false;
  CHECK(cut(96).empty());
  // On floats, twice the registers and twice the shared memory.
  target.resident_floats = true;
  target.max_shared_memory = 49152;
  CHECK(cut(192) == Cut{1, 4, 2, 1, 6, 32, 1});
  CHECK(cut(128) == Cut{1, 4, 3, 1, 4, 32, 1});
  CHECK(cut(96) == Cut{2, 2, 2, 1, 6, 32, 1});
  CHECK(cut(64) == Cut{2, 2, 2, 1, 4, 32});
  CHECK(cut(32) == Cut{4, 1, 3, 1, 4, 32});
  target.max_shared_memory = 32768;
  CHECK(cut(192) == Cut{1, 4, 1, 1, 6, 32, 1});
  CHECK(cut(96) == Cut{2, 2, 2, 1, 6, 32, 1});
  CHECK(cut(64) == Cut{2, 2, 3, 1, 4, 32, 1});
}
