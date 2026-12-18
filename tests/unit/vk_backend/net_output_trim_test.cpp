// Output ConvTranspose reduced to its first channels (net/head_split.h, keep_output_channels): each kept
// channel gives, with the interpreter, the same bits as in the whole layer, and the device follows the
// interpreter on the reduced graph; the graphs where the reduction would change something else are refused.
// And the same output stored by phases (output_by_phase), on the device in Nhwc16.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

constexpr std::int64_t kIn = 8;
constexpr std::int64_t kOut = 12;
constexpr int kKept = 5;

std::vector<float> ramp(std::size_t count, float step) {
  std::vector<float> v(count);
  for (std::size_t i = 0; i < count; ++i) v[i] = (static_cast<float>(i % 23) - 11.0F) * step;
  return v;
}

// x [1,8,6,5] → Relu → 4 × 4 ConvTranspose with stride 2, like the end of a RIFE or DistilDRBA block, 12
// outputs; extra: its output is also read by a Relu; group: groups of the ConvTranspose.
ModelBuilder model(bool extra = false, std::int64_t group = 1) {
  ModelBuilder m;
  m.input("x", {1, kIn, 6, 5});
  m.node("Relu", {"x"}, {"r"});
  m.weight("w", {kIn, kOut / group, 4, 4}, ramp(static_cast<std::size_t>(kIn * kOut / group * 16), 0.013F));
  m.weight("b", {kOut}, ramp(kOut, 0.05F));
  m.node("ConvTranspose", {"r", "w", "b"}, {"y"},
         {attr_ints("kernel_shape", {4, 4}), attr_ints("strides", {2, 2}), attr_ints("pads", {1, 1, 1, 1}),
          attr_int("group", group)});
  m.output("y");
  if (extra) {
    m.node("Relu", {"y"}, {"z"});
    m.output("z");
  }
  return m;
}

kirari::lower::Graph build(const ModelBuilder& m) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  return graph;
}

}  // namespace

TEST_CASE("Réseau : ConvTranspose de sortie réduite à ses premiers canaux",
          "[vk_backend][net][output_trim]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph whole = build(model());
  kirari::lower::Graph trimmed = whole;
  require_ok(vk::net::keep_output_channels(trimmed, kKept));
  const kirari::lower::Dims& full = whole.tensors[whole.outputs[0]].dims;
  CHECK(trimmed.tensors[trimmed.outputs[0]].dims == kirari::lower::Dims{1, kKept, full[2], full[3]});
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, kIn, 6, 5}, 7, -1.0F, 1.0F)}};
  const std::vector<kirari::lower::Value> want = run_reference(whole, inputs);
  const std::vector<kirari::lower::Value> got = run_reference(trimmed, inputs);
  REQUIRE(want.size() == 1);
  REQUIRE(got.size() == 1);
  // The kept channels, the first of the NCHW output: the same bits.
  const auto kept = static_cast<std::size_t>(kKept * full[2] * full[3]);
  REQUIRE(got[0].f.size() == kept);
  CHECK(std::vector<float>(want[0].f.begin(), want[0].f.begin() + static_cast<std::ptrdiff_t>(kept)) ==
        got[0].f);
  const std::vector<kirari::lower::Value> device = run_on_device(rig, trimmed, inputs);
  REQUIRE(device.size() == 1);
  require_close(device[0], got[0], kFp32, "y réduite");
}

TEST_CASE("Réseau : sortie réduite, refus", "[vk_backend][net][output_trim]") {
  // Outside ]0, 12[: nothing to cut, or more than the layer has.
  for (const std::int64_t channels : {std::int64_t{0}, kOut, kOut + 1}) {
    kirari::lower::Graph g = build(model());
    const auto refused = vk::net::keep_output_channels(g, static_cast<int>(channels));
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == kirari::RefusalCode::ShapeInvalid);
  }
  // Two outputs, one of them read by another node; grouped ConvTranspose.
  kirari::lower::Graph shared = build(model(true));
  CHECK_FALSE(vk::net::keep_output_channels(shared, kKept));
  kirari::lower::Graph grouped = build(model(false, 2));
  const auto refused = vk::net::keep_output_channels(grouped, kKept);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == kirari::RefusalCode::GraphInvalid);
}

TEST_CASE("Réseau : sortie rangée par phases", "[vk_backend][net][output_trim]") {
  NetRig rig = make_net_rig();
  constexpr int kGroup = 4;  // 12 outputs: 3 channels per phase of the DepthToSpace, padded to 4
  const kirari::lower::Graph whole = build(model());
  kirari::lower::Graph phased = whole;
  require_ok(vk::net::output_by_phase(phased, kGroup));
  const kirari::lower::Dims& full = whole.tensors[whole.outputs[0]].dims;
  const std::int64_t h = full[2] / 2;
  const std::int64_t w = full[3] / 2;
  CHECK(phased.tensors[phased.outputs[0]].dims == kirari::lower::Dims{1, 16 * kGroup, h, w});
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, kIn, 6, 5}, 7, -1.0F, 1.0F)}};
  const std::vector<kirari::lower::Value> want = run_reference(whole, inputs);
  const std::vector<kirari::lower::Value> got = run_reference(phased, inputs);
  REQUIRE(got.size() == 1);
  // Channel 4 c + p of Y at pixel (y, x): channel (2 (y & 1) + (x & 1)) · 4 group + p · group + c at pixel (y
  // >> 1, x >> 1), same bits; the padding is zero.
  std::size_t mismatches = 0;
  std::size_t padding = 0;
  for (std::int64_t ch = 0; ch < 16 * kGroup; ++ch) {
    const std::int64_t spatial = ch / (4 * kGroup);
    const std::int64_t p = (ch / kGroup) % 4;
    const std::int64_t c = ch % kGroup;
    for (std::int64_t y = 0; y < h; ++y) {
      for (std::int64_t x = 0; x < w; ++x) {
        const float v = got[0].f[static_cast<std::size_t>((ch * h + y) * w + x)];
        if (4 * c + p >= kOut) {
          if (v != 0.0F) ++padding;
          continue;
        }
        const std::int64_t yy = (2 * y) + (spatial / 2);
        const std::int64_t xx = (2 * x) + (spatial % 2);
        const auto at = static_cast<std::size_t>(((4 * c + p) * full[2] + yy) * full[3] + xx);
        if (v != want[0].f[at]) ++mismatches;
      }
    }
  }
  CHECK(mismatches == 0);
  CHECK(padding == 0);
  // On the device, rewritten as a single Conv or as a Conv per phase (written in place into the output): the
  // output in Nhwc16, without DepthToSpace or SpaceToDepth.
  for (const bool phases : {false, true}) {
    INFO((phases ? "une Conv par phase" : "Conv unique"));
    kirari::lower::Graph engine = phased;
    const auto stats = kirari::lower::optimize(
        engine, {.transpose_conv_channels = 256, .transpose_phases = phases, .output_nhwc_external = true});
    REQUIRE(stats.has_value());
    CHECK(stats->space_pairs == 1);
    CHECK(engine.tensors[engine.outputs[0]].layout == kirari::lower::Layout::Nhwc16);
    const std::vector<kirari::lower::Value> device = run_on_device(rig, engine, inputs);
    REQUIRE(device.size() == 1);
    // Stored per pixel: put back into planes to compare it.
    kirari::lower::Value planes = device[0];
    const std::int64_t channels = 16 * kGroup;
    for (std::int64_t ch = 0; ch < channels; ++ch) {
      for (std::int64_t i = 0; i < h * w; ++i)
        planes.f[static_cast<std::size_t>(ch * h * w + i)] =
            device[0].f[static_cast<std::size_t>(i * channels + ch)];
    }
    require_close(planes, got[0], kFp32, "y rangée par phases");
  }
}
