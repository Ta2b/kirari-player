// The duels of the autotuner (TunerOptions::duels): the kernels that no table has measured (tune/deduced.h,
// challengers) go only to the large layers of a card that offers them, are timed once per kind of layer
// against the known choice, and one stays only if its output agrees and if it wins. A device that cannot run
// them (a CPU driver, whose subgroups are too small) keeps the known choice. Where they run, without
// cooperative matrices: the choice announced, the kinds counted, nothing timed twice.
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/conv_held_stride.h"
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

bool by_lanes(const net::KernelChoice& c) {
  return c.variant.starts_with("lane_wino");
}

bool held(const net::KernelChoice& c) {
  return c.variant.starts_with("held_wino");
}

bool untried(const net::KernelChoice& c) {
  return resident(c) || by_lanes(c) || held(c);
}

// The device seen without its cooperative matrices, as on the cards the kernel is written for.
DeviceProfile without_matrices(const NetRig& rig) {
  DeviceProfile profile = profile_device(*rig.context);
  drop_matrices(profile);
  return profile;
}

}  // namespace

TEST_CASE("Duel: the untried kernels of a layer", "[vk_backend][autotune][duel][no_device]") {
  const kirari::lower::Graph graph = three_convs(64, 540, 960);
  net::Target target = amd_target();
  const auto offered = [&](std::uint64_t products, bool strict) {
    return net::challengers(target, require_value(net::candidates(graph, 1, target)), products, strict);
  };
  // Winograd in float sums first, then the one of a whole group; under the strict gate, the exact products.
  const net::KernelChoice kept_weights{.variant = "resident", .tuning = {1, 1, 120}};
  const net::KernelChoice by_group{.variant = "held_wino_f16p", .tuning = {4, 1, 4, 1, 4, 32}};
  CHECK(offered(kLarge, false) == std::vector{kept_weights, by_group});
  std::vector<net::KernelChoice> exact = offered(kLarge, true);
  REQUIRE(exact.size() == 1U);
  CHECK(exact.front().variant == "resident");
  CHECK_FALSE(net::announced_precision(exact.front()));
  // Winograd by lanes before it, each kernel in its first settings; the strict gate refuses both of its sums.
  target.lane_wino = true;
  CHECK(offered(kLarge, false) ==
        std::vector{net::KernelChoice{.variant = "lane_wino", .tuning = {4, 32, 8, 1}}, kept_weights,
                    by_group});
  CHECK(offered(kLarge, true) == exact);
  // Without paired products only packed sums remain, which the strict gate does not take.
  target.f16_dot2 = false;
  const std::vector<net::KernelChoice> packed = offered(kLarge, false);
  REQUIRE(packed.size() == 3U);
  CHECK(packed[0].variant == "lane_wino_f16p");
  CHECK(packed[1].variant == "resident_f16p");
  CHECK(packed[2] == by_group);
  CHECK(offered(kLarge, true).empty());
  // A small layer, that NVIDIA's cards time all the same; a card without the kernels.
  target = amd_target();
  CHECK(offered(kLarge / 16, false).empty());
  target.nvidia_tiles = true;
  CHECK(offered(kLarge / 16, false).size() == 2U);
  CHECK(offered(kLarge / 256, false).empty());
  target.resident = false;
  CHECK(offered(kLarge, false).empty());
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
  // A Mac.
  other.family = GpuFamily::Apple;
  other.driver = DriverKind::KosmicKrisp;
  other.target.matrix_units = false;
  CHECK(taken(other));
  // Another driver: only when forced.
  other = radv;
  other.driver = DriverKind::AmdProprietary;
  CHECK_FALSE(taken(other));
  CHECK(taken(other, true, true));
}

TEST_CASE("Duel: the cards that offer the Winograd on floats", "[vk_backend][autotune][duel][no_device]") {
  const DeviceProfile pascal{.family = GpuFamily::NvidiaPascal,
                             .driver = DriverKind::NvidiaProprietary,
                             .target = {.f16_storage = true},
                             .key = "k",
                             .stable_key = "s"};
  const auto taken = [](DeviceProfile profile, bool forced = false) {
    const bool done = take_resident_floats(profile, forced);
    CHECK(done == profile.target.resident_floats);
    CHECK((profile.key == (done ? "k:resident-floats" : "k")));
    return done;
  };
  CHECK(taken(pascal));
  DeviceProfile other = pascal;
  other.target.f16_math = true;
  CHECK_FALSE(taken(other, true));
  other = pascal;
  other.target.f16_storage = false;
  CHECK_FALSE(taken(other, true));
  other = pascal;
  other.driver = DriverKind::Radv;
  CHECK_FALSE(taken(other));
  CHECK(taken(other, true));
}

TEST_CASE("Duel: the cards that offer Winograd by lanes", "[vk_backend][autotune][duel][no_device]") {
  const DeviceProfile radv{.family = GpuFamily::AmdBeforeRdna3,
                           .driver = DriverKind::Radv,
                           .target = {.f16_math = true, .subgroup_min = 32, .subgroup_max = 64},
                           .key = "k",
                           .stable_key = "s"};
  const auto taken = [](DeviceProfile profile, bool forced = false) {
    const bool done = take_lane_wino(profile, forced);
    CHECK(done == profile.target.lane_wino);
    CHECK((profile.key == (done ? "k:wino-voies" : "k")));
    CHECK((profile.stable_key == (done ? "s:wino-voies" : "s")));
    return done;
  };
  CHECK(taken(radv));
  // Matrices in use, no float16 compute, subgroups of 16 only: never.
  DeviceProfile other = radv;
  other.target.matrix_units = true;
  CHECK_FALSE(taken(other, true));
  other = radv;
  other.target.f16_math = false;
  CHECK_FALSE(taken(other, true));
  other = radv;
  other.target.subgroup_min = other.target.subgroup_max = 16;
  CHECK_FALSE(taken(other, true));
  // Another driver: only when forced; on a Mac, its compiler spills it.
  for (const DriverKind driver :
       {DriverKind::AmdProprietary, DriverKind::NvidiaProprietary, DriverKind::KosmicKrisp}) {
    other = radv;
    other.driver = driver;
    CHECK_FALSE(taken(other));
    CHECK(taken(other, true));
  }
}

TEST_CASE("Duel: with cooperative matrices, their Winograd, in the sums that suit the card",
          "[vk_backend][autotune][duel][no_device]") {
  const kirari::lower::Graph graph = three_convs(64, 540, 960);
  DeviceProfile radeon{.family = GpuFamily::AmdRdna3,
                       .driver = DriverKind::Radv,
                       .target = {.f16_storage = true,
                                  .f16_math = true,
                                  .matrix_units = true,
                                  .matrix_first = true,
                                  .matrix_f16_acc = true,
                                  .subgroup_size = 64,
                                  .subgroup_min = 32,
                                  .subgroup_max = 64,
                                  .max_shared_memory = 65536,
                                  .max_workgroup_invocations = 1024},
                       .key = "k",
                       .stable_key = "s"};
  const auto offered = [&](DeviceProfile profile, std::uint64_t products = kLarge, bool strict = false,
                           bool forced = false) {
    const bool done = take_matrix_wino(profile, forced);
    CHECK(done == profile.target.matrix_wino);
    CHECK((profile.key == (done ? "k:wino-columns-windows" : "k")));
    CHECK((profile.stable_key == (done ? "s:wino-columns-windows" : "s")));
    const std::vector<net::KernelChoice> options = require_value(net::candidates(graph, 1, profile.target));
    std::vector<net::KernelChoice> untried = net::challengers(profile.target, options, products, strict);
    // The windows on the same matrices, another challenger (net_conv_window_test.cpp).
    std::erase_if(untried, [](const net::KernelChoice& c) { return c.variant.starts_with("window"); });
    REQUIRE(untried.size() <= 1U);
    return untried.empty() ? net::KernelChoice{} : untried.front();
  };
  // Float sums on RDNA 3, float16 ones on RDNA 4; the sums read in the registers where
  // a lane is known to hold a half column; float16 sums on a GeForce, when forced.
  CHECK(offered(radeon) == net::KernelChoice{.variant = "matrix_wino", .tuning = {4, 1, 0}});
  DeviceProfile rdna4 = radeon;
  rdna4.family = GpuFamily::AmdRdna4;
  rdna4.matrix_columns = MatrixColumns::Held;
  CHECK(offered(rdna4) == net::KernelChoice{.variant = "matrix_wino_acc16", .tuning = {4, 1, 1}});
  DeviceProfile geforce = radeon;
  geforce.family = GpuFamily::NvidiaAda;
  geforce.driver = DriverKind::NvidiaProprietary;
  CHECK(offered(geforce).variant.empty());
  CHECK(offered(geforce, kLarge, false, true) ==
        net::KernelChoice{.variant = "matrix_wino_acc16", .tuning = {4, 1, 0}});
  // A GeForce takes the windows without the Winograd, under their own keys; no other driver does.
  CHECK(take_matrix_window(geforce));
  CHECK(geforce.target.matrix_window);
  CHECK_FALSE(geforce.target.matrix_wino);
  CHECK(geforce.key == "k:windows");
  CHECK_FALSE(take_matrix_window(geforce));
  CHECK_FALSE(take_matrix_window(radeon));
  // A Winograd rounded in float16 does not go before the strict gate; a small layer has no duel.
  CHECK(offered(radeon, kLarge, true).variant.empty());
  CHECK(offered(radeon, kLarge / 16).variant.empty());
  // Another driver: only when forced; subgroups of 64 only, or no matrices: never.
  DeviceProfile other = radeon;
  other.driver = DriverKind::AmdProprietary;
  CHECK(offered(other).variant.empty());
  CHECK(offered(other, kLarge, false, true).variant == "matrix_wino");
  other.target.subgroup_min = 64;
  CHECK(offered(other, kLarge, false, true).variant.empty());
  other = radeon;
  other.target.matrix_units = other.target.matrix_first = other.target.matrix_f16_acc = false;
  CHECK(offered(other, kLarge, false, true).variant.empty());
}

TEST_CASE("Duel: with NVIDIA's cooperative matrices, the kernels that keep their weights in registers",
          "[vk_backend][autotune][duel][no_device]") {
  DeviceProfile geforce{.family = GpuFamily::NvidiaAda,
                        .driver = DriverKind::NvidiaProprietary,
                        .target = {.f16_storage = true,
                                   .f16_math = true,
                                   .matrix_units = true,
                                   .matrix_first = true,
                                   .matrix_f16_acc = true,
                                   .subgroup_size = 32,
                                   .subgroup_min = 32,
                                   .subgroup_max = 32,
                                   .max_shared_memory = 49152,
                                   .compute_units = 60,
                                   .max_workgroup_invocations = 1536},
                        .key = "k",
                        .stable_key = "s"};
  const auto offered = [](DeviceProfile profile, std::int64_t channels, bool strict = false,
                          bool forced = false) {
    const bool done = take_matrix_resident(profile, forced);
    CHECK(done == profile.target.matrix_resident);
    CHECK((profile.key == (done ? "k:matrices-registres" : "k")));
    CHECK((profile.stable_key == (done ? "s:matrices-registres" : "s")));
    const kirari::lower::Graph graph = three_convs(channels, 540, 960);
    const std::vector<net::KernelChoice> options = require_value(net::candidates(graph, 1, profile.target));
    return net::challengers(profile.target, options, kLarge, strict);
  };
  // In float16 sums, by Winograd then directly; under the strict gate, the exact products.
  const std::vector<std::uint32_t> direct{1, 1, 1, 1, 1, 120, 0};
  CHECK(offered(geforce, 64) ==
        std::vector{net::KernelChoice{.variant = "wino_resident_acc16", .tuning = {2, 1, 2, 60, 0}},
                    net::KernelChoice{.variant = "matrix_resident_acc16", .tuning = direct}});
  CHECK(offered(geforce, 64, true) ==
        std::vector{net::KernelChoice{.variant = "matrix_resident", .tuning = direct}});
  // Many channels: the direct products only.
  const std::vector<net::KernelChoice> wide = offered(geforce, 192);
  REQUIRE(wide.size() == 1U);
  CHECK(wide.front().variant == "matrix_resident_acc16");
  // Another driver: only when forced; no matrices, or subgroups of 64 only: never.
  DeviceProfile other = geforce;
  other.driver = DriverKind::Radv;
  CHECK(offered(other, 64).empty());
  CHECK(offered(other, 64, false, true).size() == 2U);
  other.target.subgroup_size = other.target.subgroup_min = other.target.subgroup_max = 64;
  CHECK(offered(other, 64, false, true).empty());
  other = geforce;
  other.target.matrix_units = other.target.matrix_first = other.target.matrix_f16_acc = false;
  CHECK(offered(other, 64).empty());
}

TEST_CASE("Duel: kernels that the device cannot run leave the known choice", "[vk_backend][autotune][duel]") {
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
  profile.target.resident = profile.target.lane_wino = true;
  auto options = require_value(net::candidates(graph, 1, profile.target));
  REQUIRE(std::ranges::any_of(options, resident));
  REQUIRE(std::ranges::any_of(options, by_lanes));
  std::erase_if(options, held);  // needs no subgroup: this device runs it
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, {}, {});
  const net::KernelChoice chosen = require_value(tuner.choose(graph, 1, options, "test"));
  CHECK(std::ranges::contains(known, chosen));
  CHECK(tuner.rejected() == 2);
  CHECK(tuner.duels() == 0);
  CHECK(tuner.timings() == 0);
}

TEST_CASE("Duel: the kernels that reach their buffers by address are timed like the others",
          "[vk_backend][autotune][duel]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  DeviceProfile profile = without_matrices(rig);
  if (!profile.target.f16_math) SKIP("no float16 compute on " << rig.context->caps().device_name);
  profile.target.resident = true;
  // A layer of stride 2, large enough for a duel, after the one that reads the image.
  kirari::lower::test::ModelBuilder m;
  const std::vector<std::int64_t> pads{1, 1, 1, 1};
  const std::vector<std::int64_t> strides{2, 2};
  m.input("x", {1, 3, 576, 640}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w0", {16, 3, 3, 3}, true, 51, 0.1F);
  add_weight(m, "w1", {32, 16, 3, 3}, true, 52, 0.1F);
  add_weight(m, "w2", {3, 32, 1, 1}, true, 53, 0.1F);
  m.node("Conv", {"x", "w0"}, {"a"}, {kirari::lower::test::attr_ints("pads", pads)});
  m.node("Relu", {"a"}, {"ra"});
  m.node("Conv", {"ra", "w1"}, {"b"},
         {kirari::lower::test::attr_ints("pads", pads), kirari::lower::test::attr_ints("strides", strides)});
  m.node("Relu", {"b"}, {"rb"});
  m.node("Conv", {"rb", "w2"}, {"y"});
  m.output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));

  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, {}, {});
  std::vector<net::KernelChoice> options = require_value(net::candidates(graph, 1, profile.target));
  std::erase_if(options, untried);
  REQUIRE(std::ranges::contains(options, net::detail::kHeldStride, &net::KernelChoice::variant));
  (void)require_value(tuner.choose(graph, 1, options, "test"));
  for (const std::string& line : tuner.decisions()) INFO(line);
  CHECK(tuner.rejected() == 0);
  CHECK(tuner.duels() == 1);
  CHECK(tuner.timings() == 4);  // each kernel twice
}

TEST_CASE("Duel: timed once per kind of layer, never without the output check",
          "[vk_backend][autotune][duel]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  DeviceProfile profile = without_matrices(rig);
  if (!take_resident(profile, rig.context->caps().subgroup_shuffle, true) || !take_lane_wino(profile, true))
    SKIP("no float16 compute, subgroups of 32 or 64, or shuffles on " << rig.context->caps().device_name);
  const kirari::lower::Graph graph = three_convs(64, 540, 960);
  std::vector<std::vector<net::KernelChoice>> options;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k)
    options.push_back(require_value(net::candidates(graph, k, profile.target)));
  REQUIRE(std::ranges::any_of(options[1], resident));
  REQUIRE(std::ranges::any_of(options[1], by_lanes));
  const std::size_t entrants = std::ranges::any_of(options[1], held) ? 4 : 3;

  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, {}, {});
  const net::KernelChoice first = require_value(tuner.choose(graph, 1, options[1], "test"));
  for (const std::string& line : tuner.decisions()) INFO(line);
  CHECK(tuner.rejected() == 0);
  CHECK(tuner.duels() == 1);
  // Each kernel is timed twice.
  CHECK(tuner.timings() == 2 * entrants);
  const bool won = untried(first);
  CHECK(tuner.duels_won() == (won ? 1U : 0U));
  // Same shapes on other weights: the same choice, without timing again.
  CHECK(require_value(tuner.choose(graph, 2, options[2], "test")) == first);
  CHECK(tuner.duels() == 1);
  CHECK(tuner.timings() == 2 * entrants);
  CHECK(tuner.reduced().size() == (net::announced_precision(first) ? 2U : 0U));
  // Both can be given back to the choice that was timed first; a layer without a duel keeps its own.
  const std::vector<net::KernelChoice> chosen{options[0].front(), first, first, options[3].front()};
  const std::vector<net::KernelChoice> known = tuner.known_choices(chosen);
  REQUIRE(known.size() == 4U);
  CHECK((known == chosen) != won);
  CHECK(known[0] == chosen[0]);
  CHECK_FALSE(untried(known[1]));
  CHECK(known[2] == known[1]);
  CHECK(known[3] == chosen[3]);

  for (const net::TunerOptions off :
       {net::TunerOptions{.verify = false}, net::TunerOptions{.duels = false}}) {
    net::Autotuner still(*rig.context, *rig.memory, *rig.pipelines, profile, {}, off, {});
    const net::KernelChoice settled = require_value(still.choose(graph, 1, options[1], "test"));
    CHECK_FALSE(untried(settled));
    CHECK(still.duels() == 0);
    CHECK(still.timings() == 0);
  }
}
