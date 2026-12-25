// The duels of the autotuner (TunerOptions::duels): a kernel that no table has measured (tune/deduced.h,
// challenger) goes only to the large layers of a card that offers it, is timed once per kind of layer against
// the known choice, and stays only if its output agrees and if it wins. A device that cannot run it (a CPU
// driver, whose subgroups are too small) keeps the known choice. Where it runs, without cooperative matrices:
// the choice announced, the kinds counted, nothing timed twice.
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/conv_resident.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;

namespace {

constexpr std::uint64_t kLarge = std::uint64_t{1} << 30;

// Two 3 × 3 of the same signature on other weights, then a third of fewer channels.
kirari::lower::Graph three_convs(std::int64_t channels, std::int64_t height, std::int64_t width) {
  kirari::lower::test::ModelBuilder m;
  const std::vector<std::int64_t> pads{1, 1, 1, 1};
  m.input("x", {1, 8, height, width}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w0", {channels, 8, 1, 1}, true, 41, 0.4F);
  add_weight(m, "w1", {channels, channels, 3, 3}, true, 42, 0.05F);
  add_weight(m, "w2", {channels, channels, 3, 3}, true, 43, 0.05F);
  add_weight(m, "w3", {8, channels, 3, 3}, true, 44, 0.05F);
  m.node("Conv", {"x", "w0"}, {"a"}).node("Relu", {"a"}, {"ra"});
  m.node("Conv", {"ra", "w1"}, {"b"}, {kirari::lower::test::attr_ints("pads", pads)});
  m.node("Relu", {"b"}, {"rb"});
  m.node("Conv", {"rb", "w2"}, {"c"}, {kirari::lower::test::attr_ints("pads", pads)});
  m.node("Relu", {"c"}, {"rc"});
  m.node("Conv", {"rc", "w3"}, {"y"}, {kirari::lower::test::attr_ints("pads", pads)});
  m.output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

net::Target amd_target() {
  return {.f16_storage = true,
          .f16_math = true,
          .f16_dot2 = true,
          .resident = true,
          .subgroup_size = 64,
          .subgroup_min = 32,
          .subgroup_max = 64,
          .max_shared_memory = 65536,
          .max_workgroup_invocations = 1024};
}

bool resident(const net::KernelChoice& c) {
  return c.variant.starts_with("resident");
}

// The device seen without its cooperative matrices, as on the cards the kernel is written for.
DeviceProfile without_matrices(const NetRig& rig) {
  DeviceProfile profile = profile_device(*rig.context);
  drop_matrices(profile);
  return profile;
}

}  // namespace

TEST_CASE("Duel: the untried kernel of a layer", "[vk_backend][autotune][duel][no_device]") {
  const kirari::lower::Graph graph = three_convs(64, 540, 960);
  net::Target target = amd_target();
  const auto offered = [&](std::uint64_t products, bool strict) {
    const std::vector<net::KernelChoice> options = require_value(net::candidates(graph, 1, target));
    const net::KernelChoice* c = net::challenger(target, options, products, strict);
    return c == nullptr ? net::KernelChoice{} : *c;
  };
  // Winograd in float sums first; under the strict gate, the exact products.
  CHECK(offered(kLarge, false) == net::KernelChoice{.variant = "resident", .tuning = {1, 1, 120}});
  const net::KernelChoice exact = offered(kLarge, true);
  CHECK(exact.variant == "resident");
  CHECK_FALSE(net::announced_precision(exact));
  // Without paired products only packed sums remain, which the strict gate does not take.
  target.f16_dot2 = false;
  CHECK(offered(kLarge, false).variant == "resident_f16p");
  CHECK(offered(kLarge, true).variant.empty());
  // A small layer, a card without the kernel.
  target = amd_target();
  CHECK(offered(kLarge / 8, false).variant.empty());
  target.resident = false;
  CHECK(offered(kLarge, false).variant.empty());
}

TEST_CASE("Duel: the cards that offer the kernel kept in registers",
          "[vk_backend][autotune][duel][no_device]") {
  const DeviceProfile radv{.family = GpuFamily::AmdBeforeRdna3,
                           .driver = DriverKind::Radv,
                           .target = {.f16_math = true, .subgroup_min = 32, .subgroup_max = 64},
                           .key = "k",
                           .stable_key = "s"};
  const auto taken = [](DeviceProfile profile, bool shuffle = true, bool forced = false) {
    const bool done = take_resident(profile, shuffle, forced);
    CHECK(done == profile.target.resident);
    CHECK((profile.key == (done ? "k:resident" : "k")));
    CHECK((profile.stable_key == (done ? "s:resident" : "s")));
    return done;
  };
  CHECK(taken(radv));
  CHECK_FALSE(taken(radv, false));
  DeviceProfile other = radv;
  other.target.matrix_units = true;
  CHECK_FALSE(taken(other, true, true));
  other = radv;
  other.target.f16_math = false;
  CHECK_FALSE(taken(other, true, true));
  other = radv;
  other.target.subgroup_min = other.target.subgroup_max = 16;
  CHECK_FALSE(taken(other, true, true));
  // A GTX 16, and an RTX, which keeps its matrices.
  other = radv;
  other.family = GpuFamily::NvidiaTuring;
  other.driver = DriverKind::NvidiaProprietary;
  other.target.subgroup_max = 32;
  CHECK(taken(other));
  other.target.matrix_units = true;
  CHECK_FALSE(taken(other));
  // Another driver: only when forced.
  other = radv;
  other.driver = DriverKind::AmdProprietary;
  CHECK_FALSE(taken(other));
  CHECK(taken(other, true, true));
}

TEST_CASE("Duel: a kernel that the device cannot run leaves the known choice",
          "[vk_backend][autotune][duel]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  DeviceProfile profile = without_matrices(rig);
  if (!profile.target.f16_math) SKIP("no float16 compute on " << rig.context->caps().device_name);
  if (net::detail::resident_lanes(profile.target) != 0)
    SKIP(rig.context->caps().device_name << " runs the kernel");
  const kirari::lower::Graph graph = three_convs(64, 88, 88);
  const auto known = require_value(net::candidates(graph, 1, profile.target));
  // The subgroups of an AMD card, which this device refuses.
  profile.target.subgroup_max = 64;
  profile.target.resident = true;
  const auto options = require_value(net::candidates(graph, 1, profile.target));
  REQUIRE(std::ranges::any_of(options, resident));
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, {}, {});
  const net::KernelChoice chosen = require_value(tuner.choose(graph, 1, options, "test"));
  CHECK_FALSE(resident(chosen));
  CHECK(std::ranges::contains(known, chosen));
  CHECK(tuner.rejected() == 1);
  CHECK(tuner.duels() == 0);
  CHECK(tuner.timings() == 0);
}

TEST_CASE("Duel: timed once per kind of layer, never without the output check",
          "[vk_backend][autotune][duel]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  DeviceProfile profile = without_matrices(rig);
  if (!take_resident(profile, rig.context->caps().subgroup_shuffle, true))
    SKIP("no float16 compute, subgroups of 32 or 64, or shuffles on " << rig.context->caps().device_name);
  const kirari::lower::Graph graph = three_convs(64, 540, 960);
  std::vector<std::vector<net::KernelChoice>> options;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k)
    options.push_back(require_value(net::candidates(graph, k, profile.target)));
  REQUIRE(std::ranges::any_of(options[1], resident));

  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, {}, {});
  const net::KernelChoice first = require_value(tuner.choose(graph, 1, options[1], "test"));
  for (const std::string& line : tuner.decisions()) INFO(line);
  CHECK(tuner.rejected() == 0);
  CHECK(tuner.duels() == 1);
  CHECK(tuner.timings() == 4);
  CHECK(tuner.duels_won() == (resident(first) ? 1U : 0U));
  // Same shapes on other weights: the same choice, without timing again.
  CHECK(require_value(tuner.choose(graph, 2, options[2], "test")) == first);
  CHECK(tuner.duels() == 1);
  CHECK(tuner.timings() == 4);
  CHECK(tuner.reduced().size() == (net::announced_precision(first) ? 2U : 0U));

  for (const net::TunerOptions off :
       {net::TunerOptions{.verify = false}, net::TunerOptions{.duels = false}}) {
    net::Autotuner still(*rig.context, *rig.memory, *rig.pipelines, profile, {}, off, {});
    CHECK_FALSE(resident(require_value(still.choose(graph, 1, options[1], "test"))));
    CHECK(still.duels() == 0);
    CHECK(still.timings() == 0);
  }
}
