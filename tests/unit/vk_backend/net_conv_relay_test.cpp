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

#include "backend_rig.h"
#include "conv_layer.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/build.h"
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
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;
using kirari::lower::test::tensor_f16;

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
    const std::vector<vk::net::KernelChoice> choices = relay_choices(graph, target);
    REQUIRE(choices[tested_node(graph)].variant == vk::net::detail::kRelay);
    const auto got =
        run_program(rig, graph, require_value(vk::net::lower(graph, choices, target)), inputs, kRelayTimeout);
    REQUIRE(got.size() == want.size());
    require_close(got[0], want[0], kReducedSums, "output");
  }
  release_pipelines(rig);
}

// The push block of an image of 40 rows of 17 pixels without slopes, what multiplies a residual, then the
// rows of the output, of x, and of the residual.
using Rows = std::array<std::uint32_t, 5>;
std::vector<std::uint32_t> band_words(std::uint32_t scale, const Rows& output, const Rows& x,
                                      const Rows& residual) {
  std::vector<std::uint32_t> out{0, 40, 0, 17, 40, 0, 0, scale, 1, 1};
  for (const Rows& rows : {output, x, residual, Rows{1, 0, 0, 0, 0}})
    out.insert(out.end(), rows.begin(), rows.end());
  return out;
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
        "net_conv_block_end_c64_by8", "net_conv_block_end_c48_by8"}) {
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
  CHECK(variant_of({.cin = 64, .cout = 64, .end = End::Residual}, target) == "relay");
  CHECK(variant_of({.cin = 64, .cout = 64, .end = End::Leaky, .leaky_input = true}, target) == "relay");
  CHECK(variant_of({.cin = 192, .cout = 192, .end = End::Same, .leaky_input = true}, target) == "relay");
  CHECK(variant_of({.cin = 384, .cout = 192, .end = End::Leaky, .leaky_input = true}, target) == "relay");
  // Another number of channels, another window, another epilogue, several images.
  CHECK(variant_of({.cin = 96, .cout = 96}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 48}, target).empty());
  CHECK(variant_of({.cin = 48, .cout = 96}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 64, .kh = 5, .kw = 5}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 64, .dilation = 2}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 64, .stride = 2}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 64, .end = End::PRelu}, target).empty());
  CHECK(variant_of({.cin = 64, .cout = 64, .n = 2}, target).empty());
  vk::net::Target without = target;
  without.relay = false;
  CHECK(variant_of(layer, without).empty());
}

TEST_CASE("Relay kernels: one group per unit of the card, any rows of the output",
          "[vk_backend][net][conv][relay][no_device]") {
  const kirari::lower::Graph graph = conv_layer({.cin = 48, .cout = 48, .end = End::BlockCat, .h = 40});
  const vk::net::Target target = relay_target(58);
  const vk::net::Program program = require_value(vk::net::lower(graph, relay_choices(graph, target), target));
  std::vector<const vk::net::Dispatch*> found;
  for (const vk::net::Dispatch& d : program.dispatches)
    if (d.shader.starts_with("net_conv_relay") || d.shader.starts_with("net_conv_block_end"))
      found.push_back(&d);
  REQUIRE(found.size() == 2U);
  CHECK(found[0]->shader == "net_conv_relay_c48");
  CHECK(found[0]->constants == std::vector<std::uint32_t>{0, 0});
  CHECK(found[0]->groups == std::array<std::uint32_t, 3>{58, 1, 1});
  CHECK(found[0]->push == band_words(0x3c003c00, {40, 0, 408, 24, 0}, {40, 0, 408, 24, 0}, {1, 0, 0, 0, 0}));
  CHECK(found[1]->shader == "net_conv_block_end_c48");
  CHECK(found[1]->constants == std::vector<std::uint32_t>{17, 40, 58, 0});
  // Its residual and its output are slices of a tensor of 96 channels.
  CHECK(found[1]->push == band_words(0, {40, 0, 816, 48, 0}, {40, 0, 408, 24, 0}, {40, 0, 816, 48, 0}));

  vk::net::Target rtx20 = target;
  rtx20.matrix_by_eight = true;
  const vk::net::Program by_eight = require_value(vk::net::lower(graph, relay_choices(graph, rtx20), rtx20));
  std::vector<std::string> shaders;
  for (const vk::net::Dispatch& d : by_eight.dispatches) shaders.push_back(d.shader);
  CHECK(std::ranges::contains(shaders, "net_conv_relay_c48_by8"));
  CHECK(std::ranges::contains(shaders, "net_conv_block_end_c48_by8"));
}

TEST_CASE("Relay kernels: a wide layer by slices of 64 channels, a dispatch for those of its inputs",
          "[vk_backend][net][conv][relay][no_device]") {
  const kirari::lower::Graph graph =
      conv_layer({.cin = 128, .cout = 192, .end = End::Leaky, .h = 40, .leaky_input = true});
  const vk::net::Target target = relay_target(58);
  const vk::net::Program program = require_value(vk::net::lower(graph, relay_choices(graph, target), target));
  std::vector<const vk::net::Dispatch*> found;
  for (const vk::net::Dispatch& d : program.dispatches)
    if (d.shader.starts_with("net_conv_relay")) found.push_back(&d);
  REQUIRE(found.size() == 2U);
  for (std::uint32_t input = 0; input < 2; ++input) {
    INFO("slice of the inputs " << input);
    const vk::net::Dispatch& d = *found[input];
    CHECK(d.shader == "net_conv_relay_c64");
    // The slope of the inputs each time, that of the outputs with the last inputs, which add to the others.
    CHECK(d.constants == (input == 0 ? std::vector<std::uint32_t>{2, 0} : std::vector<std::uint32_t>{6, 1}));
    CHECK(d.groups == std::array<std::uint32_t, 3>{58, 1, 1});
    REQUIRE(d.push.size() == kBandWords);
    CHECK(std::vector(d.push.begin() + 8, d.push.begin() + 20) ==
          std::vector<std::uint32_t>{3, 3, 40, 0, 17 * 96, 96, 0, 40, 0, 17 * 64, 64, 32 * input});
  }
  // Fewer units than slices of the outputs: a group for each of these.
  const vk::net::Target small = relay_target(2);
  const vk::net::Program few = require_value(vk::net::lower(graph, relay_choices(graph, small), small));
  CHECK(std::ranges::count_if(few.dispatches, [](const vk::net::Dispatch& d) {
          return d.shader.starts_with("net_conv_relay") && d.groups[0] == 3;
        }) == 2);
}

TEST_CASE("Relay kernels: a DepthToSpace of the outputs, its pixels as so many slices",
          "[vk_backend][net][conv][relay][no_device]") {
  const kirari::lower::Graph graph =
      conv_layer({.cin = 64, .cout = 512, .end = End::SpaceDcr, .h = 40, .space_read = true});
  const vk::net::Target target = relay_target(58);
  const vk::net::Program program = require_value(vk::net::lower(graph, relay_choices(graph, target), target));
  const auto relay = std::ranges::find_if(
      program.dispatches, [](const vk::net::Dispatch& d) { return d.shader.starts_with("net_conv_relay"); });
  REQUIRE(relay != program.dispatches.end());
  REQUIRE(relay->push.size() == kBandWords);
  // Two slices in a pixel; the rows and the pixels of the dispatch are two of the outputs.
  CHECK(std::vector(relay->push.begin() + 8, relay->push.begin() + 15) ==
        std::vector<std::uint32_t>{8, 2, 40, 0, 2 * 34 * 64, 2 * 64, 0});
}

// Their Winograd computes the zeros of a ConvTranspose's phases for nothing: one layer instead of four, a
// Concat and a DepthToSpace. Under a gate that refuses their sums, the graph keeps its phases.
TEST_CASE("Relay kernels: a ConvTranspose of their widths as one layer, under their gate only",
          "[vk_backend][net][conv][relay][passes][no_device]") {
  const TempDir dir("kirari-relay-transpose");
  ModelBuilder m;
  m.input("x", {1, 192, 12, 20}, kirari::lower::onnx::kFloat16)
      .initializer(tensor_f16("w", {192, 128, 4, 4}, weights(std::size_t{192} * 128 * 16, 71)))
      .initializer(tensor_f16("b", {128}, weights(128, 72)));
  m.node("ConvTranspose", {"x", "w", "b"}, {"y"},
         {attr_ints("strides", {2, 2}), attr_ints("pads", {1, 1, 1, 1})});
  m.output("y", kirari::lower::onnx::kFloat16);
  const ModelSpec model = write_model(dir.path(), "up", m.bytes(), TensorType::F16);
  const vk::net::BuildRequest ordinary{
      .onnx = model.onnx_path, .model_id = "up", .model_sha256 = "", .input_shape = {1, 192, 12, 20}};
  const auto convs = [&](const vk::net::BuildRequest& request, const vk::net::Target& target) {
    const kirari::lower::Graph graph = require_value(vk::net::prepare_graph(request, target));
    return std::ranges::count(graph.nodes, kirari::lower::OpKind::Conv, &kirari::lower::Node::op);
  };
  const vk::net::Target target = relay_target();
  CHECK(convs(ordinary, target) == 1);
  vk::net::Target without = target;
  without.relay = false;
  CHECK(convs(ordinary, without) == 4);
  vk::net::BuildRequest strict = ordinary;
  strict.strict = true;
  CHECK(convs(strict, target) == 4);
  vk::net::BuildRequest unchecked = ordinary;
  unchecked.unchecked = true;
  CHECK(convs(unchecked, target) == 4);
}

TEST_CASE("Relay kernels: 64 channels against the interpreter", "[vk_backend][net][conv][relay]") {
  NetRig rig = make_net_rig();
  check_layer(rig, 3, {.cin = 64, .cout = 64, .end = End::Relu, .h = 11, .w = 17});
  check_layer(rig, 3, {.cin = 64, .cout = 64, .end = End::BlockCat, .h = 21, .w = 40});
}

TEST_CASE("Relay kernels: slopes and residuals against the interpreter", "[vk_backend][net][conv][relay]") {
  NetRig rig = make_net_rig();
  check_layer(rig, 3, {.cin = 64, .cout = 64, .end = End::Leaky, .h = 11, .w = 17, .leaky_input = true});
  check_layer(rig, 3, {.cin = 64, .cout = 64, .end = End::Same, .h = 10, .w = 33, .leaky_input = true});
  check_layer(rig, 3, {.cin = 64, .cout = 64, .end = End::Residual, .h = 7, .w = 30});
  check_layer(rig, 2, {.cin = 48, .cout = 48, .end = End::Same, .h = 9, .w = 19, .leaky_input = true});
}

TEST_CASE("Relay kernels: wide layers by slices against the interpreter", "[vk_backend][net][conv][relay]") {
  NetRig rig = make_net_rig();
  check_layer(rig, 5, {.cin = 128, .cout = 64, .end = End::Relu, .h = 11, .w = 17});
  check_layer(rig, 5, {.cin = 64, .cout = 128, .end = End::Leaky, .h = 9, .w = 40, .leaky_input = true});
  check_layer(rig, 7, {.cin = 192, .cout = 192, .end = End::Same, .h = 13, .w = 21, .leaky_input = true});
}

TEST_CASE("Relay kernels: a DepthToSpace of the outputs against the interpreter",
          "[vk_backend][net][conv][relay]") {
  NetRig rig = make_net_rig();
  check_layer(rig, 4,
              {.cin = 64,
               .cout = 256,
               .end = End::SpaceDcr,
               .h = 11,
               .w = 17,
               .leaky_input = true,
               .space_read = true});
  check_layer(rig, 4, {.cin = 64, .cout = 256, .end = End::SpaceCrd, .h = 6, .w = 35, .space_read = true});
  check_layer(rig, 8, {.cin = 128, .cout = 512, .end = End::SpaceDcr, .h = 7, .w = 16, .space_read = true});
}

TEST_CASE("Relay kernels: 48 channels against the interpreter", "[vk_backend][net][conv][relay]") {
  NetRig rig = make_net_rig();
  check_layer(rig, 2, {.cin = 48, .cout = 48, .end = End::Relu, .h = 9, .w = 48});
  check_layer(rig, 2, {.cin = 48, .cout = 48, .end = End::BlockCat, .h = 18, .w = 35});
}
