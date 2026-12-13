// Soumissions de l'autotuner (Autotuner::time_passes) : une mesure ne part plus d'un seul envoi, que le
// pilote couperait au-delà de son délai (amdgpu : 2 s, carte réinitialisée). Les budgets réduits à l'extrême
// rendent le découpage visible au compteur des vkQueueSubmit, sur n'importe quel appareil.
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;

namespace {

// Une Conv 3 × 3 de 16 canaux sur 32 × 32.
kirari::lower::Graph one_conv() {
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, 16, 32, 32});
  m.weight("w", {16, 16, 3, 3}, std::vector<float>(16 * 16 * 9, 0.02F));
  m.node("Conv", {"x", "w"}, {"y"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})});
  m.output("y");
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// Les vkQueueSubmit d'une mesure du premier candidat de la Conv, aux options données.
std::uint64_t submits_of(NetRig& rig, const kirari::lower::Graph& graph, const net::TunerOptions& options) {
  const DeviceProfile profile = profile_device(*rig.context);
  std::size_t node = 0;
  while (node < graph.nodes.size() && graph.nodes[node].op != kirari::lower::OpKind::Conv) ++node;
  REQUIRE(node < graph.nodes.size());
  const auto candidates = require_value(net::candidates(graph, node, profile.target));
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, options);
  (void)require_value(tuner.measure(graph, node, candidates.front()));  // motif d'entrée envoyé une fois
  const std::uint64_t before = rig.context->queue_submits();
  const net::Measured measured = require_value(tuner.measure(graph, node, candidates.front()));
  CHECK(measured.median_us > 0.0);
  CHECK(measured.output.size() == 16U * 32U * 32U);
  return rig.context->queue_submits() - before;
}

}  // namespace

TEST_CASE("Autotuner : une mesure part en soumissions bornées par la première passe",
          "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = one_conv();
  using std::chrono::hours;
  using std::chrono::nanoseconds;
  // Première passe au-delà du seuil de lenteur : elle seule mesure, sans autre envoi de passes.
  const std::uint64_t alone = submits_of(
      rig, graph,
      {.warmup = 2, .passes = 3, .repeats = 1, .submit_budget = hours(1), .slow_pass = nanoseconds(0)});
  // Budget d'un envoi plus court que toute passe : une soumission par passe, échauffement compris.
  const std::uint64_t split = submits_of(
      rig, graph,
      {.warmup = 2, .passes = 3, .repeats = 1, .submit_budget = nanoseconds(1), .slow_pass = hours(1)});
  // Budget large : toutes les passes d'un envoi quand l'appareil horodate, une par envoi sinon.
  const std::uint64_t joined = submits_of(
      rig, graph, {.warmup = 2, .passes = 3, .repeats = 1, .submit_budget = hours(1), .slow_pass = hours(1)});
  CHECK(split == alone + 5);
  CHECK(joined >= alone + 1);
  CHECK(joined <= split);
}
