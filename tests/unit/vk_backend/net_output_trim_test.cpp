// ConvTranspose de sortie réduite à ses premiers canaux (net/head_split.h, keep_output_channels) : chaque
// canal gardé rend, à l'interpréteur, les mêmes bits que dans la couche entière, et l'appareil suit
// l'interpréteur sur le graphe réduit ; les graphes où la réduction changerait autre chose sont refusés. Et
// la même sortie rangée par phases (output_by_phase), sur l'appareil en Nhwc16.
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

// x [1,8,6,5] → Relu → ConvTranspose 4 × 4 de pas 2, comme la fin d'un bloc de RIFE ou de DistilDRBA, 12
// sorties ; extra : sa sortie est aussi lue par un Relu ; group : groupes de la ConvTranspose.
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
  // Les canaux gardés, premiers de la sortie NCHW : les mêmes bits.
  const auto kept = static_cast<std::size_t>(kKept * full[2] * full[3]);
  REQUIRE(got[0].f.size() == kept);
  CHECK(std::vector<float>(want[0].f.begin(), want[0].f.begin() + static_cast<std::ptrdiff_t>(kept)) ==
        got[0].f);
  const std::vector<kirari::lower::Value> device = run_on_device(rig, trimmed, inputs);
  REQUIRE(device.size() == 1);
  require_close(device[0], got[0], kFp32, "y réduite");
}

TEST_CASE("Réseau : sortie réduite, refus", "[vk_backend][net][output_trim]") {
  // Hors de ]0, 12[ : rien à couper, ou plus que la couche n'en a.
  for (const std::int64_t channels : {std::int64_t{0}, kOut, kOut + 1}) {
    kirari::lower::Graph g = build(model());
    const auto refused = vk::net::keep_output_channels(g, static_cast<int>(channels));
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == kirari::RefusalCode::ShapeInvalid);
  }
  // Deux sorties, dont une lue par un autre nœud ; ConvTranspose groupée.
  kirari::lower::Graph shared = build(model(true));
  CHECK_FALSE(vk::net::keep_output_channels(shared, kKept));
  kirari::lower::Graph grouped = build(model(false, 2));
  const auto refused = vk::net::keep_output_channels(grouped, kKept);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == kirari::RefusalCode::GraphInvalid);
}

TEST_CASE("Réseau : sortie rangée par phases", "[vk_backend][net][output_trim]") {
  NetRig rig = make_net_rig();
  constexpr int kGroup = 4;  // 12 sorties : 3 canaux par phase du DepthToSpace, complétés à 4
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
  // Canal 4 c + p de Y au pixel (y, x) : canal (2 (y & 1) + (x & 1)) · 4 group + p · group + c au pixel
  // (y >> 1, x >> 1), mêmes bits ; le complément est nul.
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
  // Sur l'appareil, réécrite en Conv unique ou en Conv par phase (écrites en place dans la sortie) : la
  // sortie en Nhwc16, sans DepthToSpace ni SpaceToDepth.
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
    // Rangée par pixel : remise en plans pour la comparer.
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
