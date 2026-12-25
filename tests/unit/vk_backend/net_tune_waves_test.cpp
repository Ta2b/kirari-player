// SPAN's blocks in waves (net/wave_program.h) and the choice of the waves (tune/wave_choice.h): the turns of
// the layers, the rings between them and what the arena keeps; the rings change nothing to the output; the
// waves worth timing, those kept, and the fidelity asked of them. On a small trunk (relay_rig.h).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <stop_token>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "conv_layer.h"
#include "gpu/vulkan/backend/net/conv_ends.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/wave_choice.h"
#include "lower/memory_plan.h"
#include "net_rig.h"
#include "relay_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::RefusalCode;
using kirari::lower::Graph;
using vk::net::KernelChoice;
using vk::net::Program;
using vk::net::WaveTime;
using vk::net::WaveTrial;

namespace {

// The rows of a program in waves, in the same dispatches, but layer after layer and in tensors stored whole.
Program layer_after_layer(const Program& waves, Program whole) {
  std::vector<vk::net::Dispatch> dispatches;
  for (const vk::net::Dispatch& d : whole.dispatches) {
    if (d.push.size() != kBandWords) {
      dispatches.push_back(d);
      continue;
    }
    // The same launch of the same layer: that of these weights.
    for (const vk::net::Dispatch& turn : waves.dispatches) {
      if (turn.node != d.node || turn.bindings[1] != d.bindings[1]) continue;
      vk::net::Dispatch& part = dispatches.emplace_back(d);
      part.push[0] = turn.push[0];
      part.push[1] = turn.push[1];
    }
  }
  whole.dispatches = std::move(dispatches);
  return whole;
}

// The turns of the layer that has the most.
std::size_t turns(const Graph& graph, const Program& program) {
  std::vector<std::size_t> of(graph.nodes.size(), 0);
  for (const vk::net::Dispatch& d : program.dispatches) ++of[d.node];
  return std::ranges::max(of);
}

// The bytes of the rings.
std::uint64_t kept(const WaveTrial& trial) {
  return std::accumulate(trial.program.rings.begin(), trial.program.rings.end(), std::uint64_t{0});
}

}  // namespace

// --- The program ---

TEST_CASE("Waves: the turns of the layers, their rings and the nodes that run together",
          "[vk_backend][net][waves][no_device]") {
  const Graph graph = span_trunk(64, 2, 48, 40);
  const vk::net::Target target = relay_target(4);
  const std::vector<KernelChoice> choices = relay_choices(graph, target);
  const Program whole = require_value(vk::net::lower(graph, choices, target));
  REQUIRE(std::ranges::count_if(choices, relay_kernel) == 8);
  CHECK(whole.rings.empty());
  CHECK(whole.together.empty());

  const Program program = lower_waves(graph, choices, target, 3);
  CHECK(program.dispatches.size() == whole.dispatches.size() + (2U * 8U));
  REQUIRE(program.together.size() == 1U);
  CHECK(program.together[0].last - program.together[0].first == 7U);
  // Eight outputs, of which the Concat reads three: the end of each block and the first of the last one.
  CHECK(program.together[0].elsewhere.size() == 5U);
  REQUIRE_FALSE(program.rings.empty());
  for (const std::uint64_t bytes : program.rings) {
    CHECK(bytes % (40U * 64U * 2U) == 0U);
    CHECK(bytes < 48U * 40U * 64U * 2U);
  }
  // Every row of each layer once, in order.
  std::vector<std::uint32_t> reached(graph.nodes.size(), 0);
  for (const vk::net::Dispatch& d : program.dispatches) {
    if (d.push.size() != kBandWords) continue;
    CHECK(d.push[0] == reached[d.node]);
    CHECK(d.push[1] > d.push[0]);
    reached[d.node] = d.push[1];
  }
  CHECK(std::ranges::count(reached, 48U) == 8);

  // The arena no longer holds what the rings do.
  const auto arena = [&](const Program& p) {
    return require_value(kirari::lower::plan_memory(graph, 256, p.aliases, p.together)).arena_bytes;
  };
  CHECK(arena(program) <= arena(whole));
  // Images that any cache holds; one that holds nothing; no layer by bands of rows.
  require_refusal(vk::net::lower(graph, choices, target, 48U << 20U), RefusalCode::InputMismatch);
  require_refusal(vk::net::lower(graph, choices, target, 1), RefusalCode::InputMismatch);
  const std::vector<KernelChoice> direct = require_value(vk::net::default_choices(graph, target));
  require_refusal(vk::net::lower(graph, direct, target, 48U << 20U), RefusalCode::InputMismatch);
}

TEST_CASE("Waves: chains apart, the same rings, and no place for what they hold",
          "[vk_backend][net][waves][no_device]") {
  const Graph graph = three_chains(59, 36);
  const vk::net::Target target = relay_target(4);
  const std::vector<KernelChoice> choices = relay_choices(graph, target);
  REQUIRE(std::ranges::count_if(choices, relay_kernel) == 8);
  const Program program = lower_waves(graph, choices, target, 3);
  // The layer to 128 channels, whose rows are twice as long, is between the first two chains.
  REQUIRE(program.together.size() == 3U);
  std::vector<kirari::lower::TensorId> elsewhere;
  for (const kirari::lower::Together& t : program.together) {
    CHECK(t.elsewhere.size() == t.last - t.first);
    elsewhere.insert(elsewhere.end(), t.elsewhere.begin(), t.elsewhere.end());
  }
  CHECK(elsewhere.size() == 4U);
  CHECK(program.rings.size() <= 2U);
  // Any launch of a layer that would bind one of these tensors would find no room in the arena for it.
  for (const vk::net::Dispatch& d : program.dispatches)
    for (const vk::net::Binding& b : d.bindings) {
      if (b.kind != vk::net::BindingKind::Tensor) continue;
      INFO("node " << d.node << " binds " << graph.tensors[b.index].name);
      CHECK_FALSE(std::ranges::contains(elsewhere, b.index));
    }
}

TEST_CASE("Waves: the rings change nothing to the output", "[vk_backend][net][waves]") {
  const std::int64_t channels = GENERATE(64, 48, 0);
  NetRig rig = make_net_rig();
  const vk::net::Target target = relay_forms(rig, 3).back().target;
  // 0: several chains, of layers of one launch or two.
  const Graph graph = channels == 0 ? three_chains(43, 36) : span_trunk(channels, 2, 43, 36);
  const std::vector<KernelChoice> choices = relay_choices(graph, target);
  const auto run = [&](Program program, std::span<const kirari::lower::NamedValue> inputs) {
    return run_program(rig, graph, std::move(program), inputs, kRelayTimeout)[0];
  };
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, kLayerInputs, 43, 36}, 71)}};
  const Program whole = require_value(vk::net::lower(graph, choices, target));
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  for (const std::uint32_t waves : {2U, 4U}) {
    INFO(channels << " channels, " << waves << " waves");
    const Program program = lower_waves(graph, choices, target, waves);
    const kirari::lower::Value got = run(program, inputs);
    // A tile that starts on another row than in the whole image rounds otherwise: close to the interpreter,
    // and the same to the bit as the same rows without rings.
    require_close(got, want[0], kReducedSums, "waves");
    CHECK(got.f == run(layer_after_layer(program, whole), inputs).f);
  }
}

// --- Their choice ---

TEST_CASE("Waves: those worth timing", "[vk_backend][waves][autotune][no_device]") {
  const vk::net::Target target = relay_target(58);
  const auto trials_of = [&](const Graph& graph, const std::vector<KernelChoice>& choices) {
    return require_value(vk::net::wave_trials(graph, choices, target));
  };
  const Graph span = span_trunk(64, 8, 540, 960);
  // Whatever the duels kept for its layers, the whole network with it, then every block by bands.
  const std::vector<KernelChoice> settled = require_value(vk::net::default_choices(span, target));
  const std::vector<WaveTrial> trials = trials_of(span, settled);
  REQUIRE(trials.size() >= 6U);
  CHECK(trials.front().cache == 0U);
  CHECK(trials.front().choices == settled);
  CHECK(trials.front().program.rings.empty());
  for (std::size_t k = 1; k < trials.size(); ++k) {
    INFO("for a cache of " << trials[k].cache << " bytes");
    CHECK(std::ranges::count_if(trials[k].choices, relay_kernel) == 32);
    CHECK(kept(trials[k]) <= trials[k].cache);
    if (k == 1) continue;
    // The smaller the cache, the less the waves keep of each layer; never twice the same ones.
    CHECK(trials[k].cache < trials[k - 1].cache);
    CHECK(kept(trials[k]) < kept(trials[k - 1]));
    CHECK(turns(span, trials[k].program) >= turns(span, trials[k - 1].program));
  }
  // A whole SPAN: also the network that the duels settled with only the layers that they cannot time.
  const Graph network = small_span(64, 3, 540, 960);
  const std::vector<KernelChoice> plain = require_value(vk::net::default_choices(network, target));
  const std::vector<WaveTrial> more = trials_of(network, plain);
  REQUIRE(more.size() >= 6U);
  CHECK(more[0].cache == 0U);
  CHECK(more[1].cache == 0U);
  CHECK(more[2].cache > 0U);
  CHECK(more.front().choices == plain);
  const auto both_ends = [](const WaveTrial& t) {
    return std::ranges::count_if(t.choices, vk::net::detail::ends_kernel);
  };
  CHECK(both_ends(more[0]) == 0);
  CHECK(std::ranges::none_of(more[1].choices, relay_kernel));
  CHECK(more[1].program.rings.empty());
  for (const WaveTrial& t : std::span(more).subspan(1)) CHECK(both_ends(t) == 2);
  // Three blocks and the layer that gives the image.
  for (const WaveTrial& t : std::span(more).subspan(2))
    CHECK(std::ranges::count_if(t.choices, relay_kernel) == 13);
  // Any of these caches holds such images whole.
  const Graph low = span_trunk(48, 2, 43, 36);
  CHECK(trials_of(low, relay_choices(low, target)).empty());
  // Nothing to run by bands of rows.
  const Graph alone = conv_layer({.cin = 64, .cout = 64, .h = 64});
  CHECK(trials_of(alone, relay_choices(alone, target)).empty());
  vk::net::Target without = target;
  without.relay = false;
  CHECK(require_value(vk::net::wave_trials(span, settled, without)).empty());
}

TEST_CASE("Waves: refused by the gate, layers given back from the input on",
          "[vk_backend][waves][autotune][no_device]") {
  const vk::net::Target target = relay_target(58);
  const Graph graph = span_trunk(48, 5, 540, 960);
  const std::vector<KernelChoice> settled = require_value(vk::net::default_choices(graph, target));
  const std::vector<WaveTrial> trials = require_value(vk::net::wave_trials(graph, settled, target));
  REQUIRE(trials.size() > 2U);
  const std::vector<WaveTrial> rests =
      require_value(vk::net::partial_trials(graph, target, trials.front(), trials[2]));
  // Twenty layers: five, ten then fifteen given back; none is left for the last quarter.
  REQUIRE(rests.size() == 3U);
  for (std::size_t k = 0; k < rests.size(); ++k) {
    INFO("set " << k);
    CHECK(rests[k].cache == trials[2].cache);
    std::vector<bool> by_bands;
    for (std::size_t node = 0; node < graph.nodes.size(); ++node)
      if (relay_offer(graph, node, target)) by_bands.push_back(relay_kernel(rests[k].choices[node]));
    REQUIRE(by_bands.size() == 20U);
    CHECK(std::ranges::is_sorted(by_bands));
    CHECK(std::ranges::count(by_bands, false) == static_cast<std::ptrdiff_t>(5 * (k + 1)));
  }
  CHECK(require_value(vk::net::partial_trials(graph, target, trials[2], trials[2])).empty());
}

TEST_CASE("Waves: the fastest, and the first of those as fast", "[vk_backend][waves][autotune][no_device]") {
  CHECK(vk::net::fastest_trial({}) == 0U);
  CHECK(vk::net::fastest_trial(std::vector<WaveTime>{{0, 23.3}, {9, 12.0}, {8, 11.0}, {7, 11.5}}) == 2U);
  CHECK(vk::net::fastest_trial(std::vector<WaveTime>{{0, 23.3}, {9, 11.1}, {8, 11.05}, {7, 11.0}}) == 1U);
  CHECK(vk::net::fastest_trial(std::vector<WaveTime>{{0, 10.05}, {9, 10.0}, {8, 12.0}}) == 0U);
  CHECK(vk::net::fastest_trial(std::vector<WaveTime>{{0, 23.3}, {0, 20.0}, {9, 21.0}}) == 1U);
}

TEST_CASE("Waves: timed on the device, kept if they are as faithful", "[vk_backend][waves][autotune]") {
  NetRig rig = make_net_rig();
  const RelayForm relay = relay_forms(rig, 3).back();
  const Graph graph = span_trunk(48, 1, 43, 36);
  const std::vector<KernelChoice> choices = relay_choices(graph, relay.target);
  // cache: any number, but for 0, that of the whole layers.
  const auto trial = [&](const std::vector<KernelChoice>& with, std::uint32_t waves) {
    return WaveTrial{
        .cache = waves - 1, .choices = with, .program = lower_waves(graph, with, relay.target, waves)};
  };
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, kLayerInputs, 43, 36}, 71)}};
  // A CPU driver compiles these modules at their first run, longer than the clock waits.
  (void)run_program(rig, graph, require_value(vk::net::lower(graph, choices, relay.target)), inputs,
                    kRelayTimeout);
  const auto choose = [&](std::vector<WaveTrial> trials, const std::stop_token& stop = {}) {
    return vk::net::choose_waves(*rig.context, *rig.memory, *rig.pipelines, graph, relay.target,
                                 std::move(trials), false, stop);
  };

  const WaveTrial whole = trial(choices, 1);
  const vk::net::WaveChoice timed = require_value(choose({whole, trial(choices, 2)}));
  REQUIRE(timed.times.size() == 2U);
  for (const WaveTime& t : timed.times) CHECK(t.ms > 0.0);
  CHECK(timed.kept.cache == timed.times[vk::net::fastest_trial(timed.times)].cache);
  CHECK(timed.kept.choices == choices);
  CHECK(timed.given_back == 0U);

  // Another program in the place of the waves, sooner done: kept if it is as faithful as the whole images.
  WaveTrial sooner = trial(require_value(vk::net::default_choices(graph, relay.target)), 1);
  sooner.cache = 1;
  if (relay.form == vk::net::MatrixForm::Emulated) {
    const vk::net::WaveChoice kept = require_value(choose({whole, sooner}));
    CHECK(kept.kept.cache == 1U);
    CHECK(kept.kept.choices == sooner.choices);
    CHECK(kept.whole_db > 40.0);
    CHECK(kept.waves_db > kept.whole_db);
  }
  // Without its last turn, nobody writes the output, which does not pass for that of the run before; under
  // the choices of the whole images, no layer to give back.
  WaveTrial silent{.cache = 1, .choices = choices, .program = sooner.program};
  silent.program.dispatches.pop_back();
  const vk::net::WaveChoice refused = require_value(choose({whole, silent}));
  CHECK(refused.kept.cache == 0U);
  CHECK(refused.given_back == 0U);
  if (refused.waves_db != 0.0) CHECK(refused.waves_db < refused.whole_db);

  std::stop_source stop;
  stop.request_stop();
  require_refusal(choose({whole, sooner}, stop.get_token()), RefusalCode::Cancelled);
}
