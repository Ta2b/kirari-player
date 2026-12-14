// ConvTranspose de sortie réduite à ses premiers canaux (net/head_split.h, keep_output_channels) : chaque
// canal gardé rend, à l'interpréteur, les mêmes bits que dans la couche entière, et l'appareil suit
// l'interpréteur sur le graphe réduit ; les graphes où la réduction changerait autre chose sont refusés.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "lower/graph.h"
#include "lower/import.h"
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
