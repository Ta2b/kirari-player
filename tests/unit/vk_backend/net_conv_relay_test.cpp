// The kernels of SPAN's blocks with their weights in the registers of a whole unit of the card
// (net/conv_relay.h): the cards that take them; offered under Target::relay only, behind the known kernels
// and never under the strict gate; lowered with their constants, one group per unit; each gives back the
// interpreter, on images that no tile fills, at both widths, in every form that the device runs
// (relay_rig.h).
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "conv_layer.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/conv_relay.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "kirari_vk_backend_spirv.h"
#include "net_rig.h"
#include "relay_rig.h"
#include "spirv_shared.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

std::string variant_of(const Layer& layer, const vk::net::Target& target) {
  const kirari::lower::Graph graph = conv_layer(layer);
  const auto choice = relay_offer(graph, tested_node(graph), target);
  return choice ? choice->variant : "";
}

void check_layer(NetRig& rig, std::uint32_t units, const Layer& layer) {
  const kirari::lower::Graph graph = conv_layer(layer);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, kLayerInputs, layer.h, layer.w}, 67)}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  for (const auto& [form, target] : relay_forms(rig, units)) {
    INFO(layer.cin << " channels, end " << static_cast<int>(layer.end) << ", " << layer.h << " × " << layer.w
                   << ", " << form_name(form));
    const std::vector<vk::net::KernelChoice> choices = relay_choices(graph, target, false);
    REQUIRE(choices[tested_node(graph)].variant == vk::net::detail::kRelay);
    const auto got =
        run_program(rig, graph, require_value(vk::net::lower(graph, choices, target)), inputs, kRelayTimeout);
    REQUIRE(got.size() == want.size());
    require_close(got[0], want[0], kReducedSums, "output");
  }
  release_pipelines(rig);
}

}  // namespace

// NVIDIA's compiler moves to memory an array read at a place it does not know, and with it the weights that
// these kernels are there to keep in registers.
TEST_CASE("Relay kernels: no loop to unroll and no unknown place left to the driver", "[no_device][relay]") {
#ifndef KIRARI_SPIRV_OPT_FOUND
  SKIP("built without spirv-opt, which unrolls these loops");
#endif
  for (const std::string_view name :
       {"net_conv_relay_c64", "net_conv_relay_c48", "net_conv_relay_c64_by8", "net_conv_relay_c48_by8",
        "net_conv_relay_c64_planes", "net_conv_relay_c48_planes", "net_conv_relay_c64_planes_by8",
        "net_conv_relay_c48_planes_by8", "net_conv_block_end_c64", "net_conv_block_end_c48",
        "net_conv_block_end_c64_by8", "net_conv_block_end_c48_by8", "net_conv_relay_end_c48",
        "net_conv_relay_end_c48_by8"}) {
    INFO(name);
    const auto left = spirv_left_to_driver(vk::net::spirv::words(name));
    REQUIRE(left);
    CHECK(left->loops == 0);
    CHECK(left->places == 0);
  }
}

TEST_CASE("Relay kernels: the cards that keep their weights in registers",
          "[vk_backend][net][conv][relay][no_device]") {
  const vk::DeviceProfile rtx{.family = vk::GpuFamily::NvidiaAda,
                              .driver = vk::DriverKind::NvidiaProprietary,
                              .matrix_thin = true,
                              .target = relay_target(60),
                              .key = "k",
                              .stable_key = "s"};
  const auto taken = [](vk::DeviceProfile card) {
    card.target.relay = false;
    const vk::DeviceProfile before = card;
    const bool done = vk::take_relay(card);
    CHECK(done == card.target.relay);
    CHECK((card.key != before.key) == done);
    CHECK((card.stable_key != before.stable_key) == done);
    return done;
  };
  CHECK(taken(rtx));
  const auto with = [&](auto change) {
    vk::DeviceProfile card = rtx;
    change(card);
    return card;
  };
  CHECK(taken(with([](vk::DeviceProfile& c) { c.family = vk::GpuFamily::NvidiaAmpere; })));
  CHECK(taken(with([](vk::DeviceProfile& c) { c.family = vk::GpuFamily::NvidiaBlackwell; })));
  // An RTX 20 in products of eight inputs only: those of sixteen are wrong there.
  const auto turing = [](vk::DeviceProfile& c) { c.family = vk::GpuFamily::NvidiaTuring; };
  CHECK_FALSE(taken(with(turing)));
  CHECK(taken(with([&](vk::DeviceProfile& c) {
    turing(c);
    c.target.matrix_by_eight = true;
  })));
  // Another card, another driver.
  CHECK_FALSE(taken(with([](vk::DeviceProfile& c) { c.family = vk::GpuFamily::AmdRdna3; })));
  CHECK_FALSE(taken(with([](vk::DeviceProfile& c) { c.driver = vk::DriverKind::Other; })));
  // One thing missing.
  CHECK_FALSE(taken(with([](vk::DeviceProfile& c) { c.matrix_thin = false; })));
  CHECK_FALSE(taken(with([](vk::DeviceProfile& c) { c.target.f16_math = false; })));
  CHECK_FALSE(taken(with([](vk::DeviceProfile& c) { c.target.compute_units = 0; })));
  CHECK_FALSE(taken(with([](vk::DeviceProfile& c) { c.target.subgroup_size = 16; })));
  CHECK_FALSE(taken(with([](vk::DeviceProfile& c) { c.target.max_shared_memory = 32768; })));
  CHECK_FALSE(taken(with([](vk::DeviceProfile& c) { c.target.max_workgroup_invocations = 128; })));
  vk::DeviceProfile without = rtx;
  vk::drop_matrices(without);
  CHECK_FALSE(taken(without));
}

TEST_CASE("Relay kernels: timed on the large layers, never under the strict gate",
          "[vk_backend][net][conv][relay][autotune][no_device]") {
  constexpr std::uint64_t kLarge = std::uint64_t{540} * 960 * 64 * 64 * 9;
  const vk::net::Target target = relay_target();
  for (const End end : {End::Relu, End::Block}) {
    const kirari::lower::Graph graph = conv_layer({.cin = 64, .cout = 64, .end = end, .h = 540, .w = 960});
    for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
      const auto offer = relay_offer(graph, n, target);
      if (!offer) continue;
      INFO(offer->variant);
      const auto all = require_value(vk::net::candidates(graph, n, target));
      CHECK(vk::net::low_precision(*offer));
      CHECK(vk::net::announced_precision(*offer));
      const auto tried = vk::net::challengers(target, all, kLarge, false);
      CHECK(std::ranges::find(tried, *offer) != tried.end());
      CHECK(std::ranges::none_of(vk::net::challengers(target, all, kLarge, true), relay_kernel));
    }
  }
}

TEST_CASE("Relay kernels: the layers they take, never first, and only under Target::relay",
          "[vk_backend][net][conv][relay][no_device]") {
  const vk::net::Target target = relay_target();
  const Layer layer{.cin = 64, .cout = 64, .end = End::Relu, .h = 540, .w = 960};
  CHECK(variant_of(layer, target) == "relay");
  CHECK(variant_of({.cin = 48, .cout = 48, .end = End::Plain}, target) == "relay");
  CHECK(variant_of({.cin = 64, .cout = 64, .end = End::Block}, target) == "relay");
  // Another number of channels, another window, another epilogue, several images, an input to activate.
  CHECK(variant_of({.cin = 96, .cout = 96}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 48}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 64, .kh = 1, .kw = 1}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 64, .dilation = 2}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 64, .stride = 2}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 64, .end = End::PRelu}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 64, .end = End::Residual}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 64, .n = 2}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 64, .leaky_input = true}, target).empty());
  vk::net::Target without = target;
  without.relay = false;
  CHECK(variant_of(layer, without).empty());
}

TEST_CASE("Relay kernels: one group per unit of the card, any rows of the output",
          "[vk_backend][net][conv][relay][no_device]") {
  const kirari::lower::Graph graph = conv_layer({.cin = 48, .cout = 48, .end = End::BlockCat, .h = 40});
  const vk::net::Target target = relay_target(58);
  const vk::net::Program program =
      require_value(vk::net::lower(graph, relay_choices(graph, target, false), target));
  std::vector<const vk::net::Dispatch*> found;
  for (const vk::net::Dispatch& d : program.dispatches)
    if (d.shader.starts_with("net_conv_relay") || d.shader.starts_with("net_conv_block_end"))
      found.push_back(&d);
  REQUIRE(found.size() == 2U);
  CHECK(found[0]->shader == "net_conv_relay_c48");
  CHECK(found[0]->constants == std::vector<std::uint32_t>{17, 40, 58, 0});
  CHECK(found[0]->groups == std::array<std::uint32_t, 3>{58, 1, 1});
  CHECK(found[0]->push == std::vector<std::uint32_t>{0, 40, 0, 40, 0, 24, 40, 0, 24, 1, 0, 0, 1, 0, 0});
  CHECK(found[1]->shader == "net_conv_block_end_c48");
  CHECK(found[1]->constants == std::vector<std::uint32_t>{17, 40, 58, 0});
  // Its residual and its output are slices of a tensor of 96 channels.
  CHECK(found[1]->push == std::vector<std::uint32_t>{0, 40, 0, 40, 0, 48, 40, 0, 24, 40, 0, 48, 1, 0, 0});

  vk::net::Target rtx20 = target;
  rtx20.matrix_by_eight = true;
  const vk::net::Program by_eight =
      require_value(vk::net::lower(graph, relay_choices(graph, rtx20, false), rtx20));
  std::vector<std::string> shaders;
  for (const vk::net::Dispatch& d : by_eight.dispatches) shaders.push_back(d.shader);
  CHECK(std::ranges::contains(shaders, "net_conv_relay_c48_by8"));
  CHECK(std::ranges::contains(shaders, "net_conv_block_end_c48_by8"));
}

TEST_CASE("Relay kernels: 64 channels against the interpreter", "[vk_backend][net][conv][relay]") {
  NetRig rig = make_net_rig();
  check_layer(rig, 3, {.cin = 64, .cout = 64, .end = End::Relu, .h = 11, .w = 17});
  check_layer(rig, 3, {.cin = 64, .cout = 64, .end = End::BlockCat, .h = 21, .w = 40});
}

TEST_CASE("Relay kernels: 48 channels against the interpreter", "[vk_backend][net][conv][relay]") {
  NetRig rig = make_net_rig();
  check_layer(rig, 2, {.cin = 48, .cout = 48, .end = End::Relu, .h = 9, .w = 48});
  check_layer(rig, 2, {.cin = 48, .cout = 48, .end = End::BlockCat, .h = 18, .w = 35});
}
