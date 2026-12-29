// The number of waves of a network, by the clock; the contract is in wave_choice.h.
#include "gpu/vulkan/backend/tune/wave_choice.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <format>
#include <functional>
#include <numeric>
#include <utility>

#include "gpu/vulkan/backend/net/conv_matrix_wino.h"
#include "gpu/vulkan/backend/net/conv_relay.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/two_nodes.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/buffer.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace {

// Of SPAN at 1080p, 540 rows: bands of 180 to 44 rows.
constexpr std::array<std::uint32_t, 7> kWaveCounts{3, 4, 5, 6, 7, 9, 12};

// The choices with the kernels that take two nodes in, then with every kernel that runs by bands of rows, for
// each layer that has one, and how many have.
struct ByBands {
  std::vector<KernelChoice> two;
  std::vector<KernelChoice> all;
  std::size_t layers = 0;
};
ByBands by_bands(const lower::Graph& graph, std::span<const KernelChoice> choices, const Target& target) {
  ByBands out{.two = {choices.begin(), choices.end()}, .all = {choices.begin(), choices.end()}};
  lower::GraphIndex nodes(graph);
  for (std::size_t node = 0; node < choices.size(); ++node) {
    std::vector<KernelChoice> bands;
    detail::add_relay_candidates(graph, graph.nodes[node], target, bands);
    if (auto wino = detail::matrix_wino_in_waves(graph, graph.nodes[node], target))
      bands.push_back(std::move(*wino));
    if (auto taken = detail::two_nodes(graph, nodes, node, target)) {
      bands.push_back(std::move(taken->choice));
      out.two[node] = bands.back();
    }
    if (bands.empty()) continue;
    out.all[node] = std::move(bands.back());
    ++out.layers;
  }
  return out;
}

// Where the trials of a network run.
struct Bench {
  VkContext& context;
  MemoryAllocator& memory;
  PipelineCache& pipelines;
  const lower::Graph& graph;
  const Target& target;
  const std::stop_token& stop;
};

using Milliseconds = std::chrono::duration<double, std::milli>;

// The shortest of the runs that kMeasured holds, after as many that raise the clock of the card, idle while
// the engine was made.
std::expected<double, Refusal> shortest_run(VkContext& context, Recording& recording) {
  constexpr Milliseconds kMeasured{60.0};
  constexpr int kLeast = 2;
  double least = 0.0;
  for (const bool counted : {false, true}) {
    Milliseconds spent{0.0};
    for (int run = 0; run < kLeast || spent < kMeasured; ++run) {
      const auto start = std::chrono::steady_clock::now();
      if (auto ok = context.submit(recording); !ok) return std::unexpected(ok.error());
      if (auto ok = context.wait_on_host(recording.last_run()); !ok) return std::unexpected(ok.error());
      const Milliseconds took = std::chrono::steady_clock::now() - start;
      spent += took;
      if (counted) least = run == 0 ? took.count() : std::min(least, took.count());
    }
  }
  return least;
}

// A drift of the clock spreads over both. Now and then, an engine takes up to a half longer on a T4, in all
// its runs, and the next one of the same network does not: such a measurement says nothing of the kernels.
double two_measurements(double a, double b) {
  constexpr double kApart = 1.1;
  return std::max(a, b) > kApart * std::min(a, b) ? std::min(a, b) : (a + b) / 2.0;
}

std::expected<std::vector<WaveTime>, Refusal> time_waves(const Bench& bench,
                                                         std::span<const WaveTrial> trials) {
  const auto& [context, memory, pipelines, graph, target, stop] = bench;
  auto inputs = gate_inputs(context, memory, graph);
  if (!inputs) return std::unexpected(inputs.error());
  std::vector<Buffer> outputs;
  for (const lower::TensorId id : graph.outputs) {
    auto buffer =
        Buffer::create(context, memory, std::max<std::uint64_t>(lower::storage_bytes(graph.tensors[id]), 4),
                       MemoryUse::Device);
    if (!buffer) return std::unexpected(buffer.error());
    outputs.push_back(std::move(*buffer));
  }
  std::vector<BufferView> in_views;
  std::vector<BufferView> out_views;
  in_views.reserve(inputs->size());
  out_views.reserve(outputs.size());
  for (const Buffer& b : *inputs) in_views.push_back(b.view());
  for (const Buffer& b : outputs) out_views.push_back(b.view());

  std::vector<WaveTime> times(trials.size());
  for (std::size_t k = 0; k < trials.size(); ++k) times[k].waves = trials[k].waves;
  for (std::size_t turn = 0; turn < 2 * trials.size(); ++turn) {
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "build stopped while waves were timed");
    const std::size_t k = turn < trials.size() ? turn : (2 * trials.size()) - 1 - turn;
    // One engine at a time: each has an arena of its own.
    auto engine = NetEngine::create(context, memory, pipelines, graph, trials[k].program);
    if (!engine) return std::unexpected(engine.error());
    auto recording = (*engine)->recording(in_views, out_views);
    if (!recording) return std::unexpected(recording.error());
    const auto ms = shortest_run(context, **recording);
    if (!ms) return std::unexpected(ms.error());
    times[k].ms = turn < trials.size() ? *ms : two_measurements(times[k].ms, *ms);
  }
  return times;
}

// The trial that the gate refuses, in part: the first of those of partial_trials that passes, kept if it is
// still ahead of the first trial, whole.
std::expected<void, Refusal> give_back(const Bench& bench, const WaveTrial& whole, const WaveTrial& refused,
                                       bool strict, WaveChoice& choice) {
  const auto& [context, memory, pipelines, graph, target, stop] = bench;
  auto rests = partial_trials(graph, target, whole, refused);
  if (!rests) return std::unexpected(rests.error());
  if (rests->empty()) return {};
  std::vector<Program> programs;
  for (const WaveTrial& rest : *rests) programs.push_back(rest.program);
  const auto db = program_fidelity(context, memory, pipelines, graph, target, std::move(programs));
  if (!db) return std::unexpected(db.error());
  const auto passing = std::ranges::find_if(
      *db, [&](double d) { return passes_gate(choice.whole_db, d, strict, kGateUpscalerDb); });
  if (passing == db->end()) return {};
  const std::vector<WaveTrial> two{whole,
                                   std::move((*rests)[static_cast<std::size_t>(passing - db->begin())])};
  const auto times = time_waves(bench, two);
  if (!times) return std::unexpected(times.error());
  if (fastest_trial(*times) == 0) return {};
  choice.kept = two.back();
  choice.given_back =
      std::transform_reduce(choice.kept.choices.begin(), choice.kept.choices.end(), refused.choices.begin(),
                            std::size_t{0}, std::plus{}, std::not_equal_to{});
  choice.kept_db = *passing;
  choice.kept_ms = times->back().ms;
  return {};
}

}  // namespace

std::expected<std::vector<WaveTrial>, Refusal> wave_trials(const lower::Graph& graph,
                                                           std::span<const KernelChoice> choices,
                                                           const Target& target) {
  std::vector<WaveTrial> trials;
  const ByBands bands = by_bands(graph, choices, target);
  if (bands.layers < 2) return trials;
  auto whole = lower(graph, choices, target);
  if (!whole) return std::unexpected(whole.error());
  trials.push_back({.waves = 1, .choices = {choices.begin(), choices.end()}, .program = std::move(*whole)});
  if (bands.two != trials.front().choices) {
    auto program = lower(graph, bands.two, target);
    if (!program) return std::unexpected(program.error());
    trials.push_back({.waves = 1, .choices = bands.two, .program = std::move(*program)});
  }
  for (const std::uint32_t waves : kWaveCounts) {
    auto program = lower(graph, bands.all, target, waves);
    if (program)
      trials.push_back({.waves = waves, .choices = bands.all, .program = std::move(*program)});
    else if (program.error().code != RefusalCode::InputMismatch)
      return std::unexpected(program.error());
  }
  if (trials.size() == 1) trials.clear();
  return trials;
}

std::expected<std::vector<WaveTrial>, Refusal> partial_trials(const lower::Graph& graph, const Target& target,
                                                              const WaveTrial& whole,
                                                              const WaveTrial& waves) {
  std::vector<WaveTrial> trials;
  for (GateSet& set : gate_order(waves.choices, whole.choices, whole.choices)) {
    if (set.verdict != GateVerdict::GivenBack) continue;
    auto program = lower(graph, set.choices, target, waves.waves);
    if (program)
      trials.push_back(
          {.waves = waves.waves, .choices = std::move(set.choices), .program = std::move(*program)});
    else if (program.error().code != RefusalCode::InputMismatch)
      return std::unexpected(program.error());
  }
  return trials;
}

std::size_t fastest_trial(std::span<const WaveTime> times) {
  constexpr double kTie = 1.01;
  if (times.empty()) return 0;
  const double least = std::ranges::min(times, {}, &WaveTime::ms).ms;
  const auto first = std::ranges::find_if(times, [&](const WaveTime& t) { return t.ms <= kTie * least; });
  return static_cast<std::size_t>(first - times.begin());
}

std::expected<WaveChoice, Refusal> choose_waves(VkContext& context, MemoryAllocator& memory,
                                                PipelineCache& pipelines, const lower::Graph& graph,
                                                const Target& target, std::vector<WaveTrial> trials,
                                                bool strict, const std::stop_token& stop) {
  const Bench bench{context, memory, pipelines, graph, target, stop};
  auto times = time_waves(bench, trials);
  if (!times) return std::unexpected(times.error());
  WaveChoice choice{.times = std::move(*times)};
  const std::size_t rank = fastest_trial(choice.times);
  if (rank == 0) {
    choice.kept = std::move(trials.front());
    return choice;
  }
  WaveTrial& fastest = trials[rank];
  const auto db =
      program_fidelity(context, memory, pipelines, graph, target, {trials.front().program, fastest.program});
  if (!db) return std::unexpected(db.error());
  choice.whole_db = db->front();
  choice.waves_db = db->back();
  if (passes_gate(choice.whole_db, choice.waves_db, strict, kGateUpscalerDb)) {
    choice.kept = std::move(fastest);
    return choice;
  }
  if (auto ok = give_back(bench, trials.front(), fastest, strict, choice); !ok)
    return std::unexpected(ok.error());
  if (choice.given_back == 0) choice.kept = std::move(trials.front());
  return choice;
}

std::string waves_line(const WaveChoice& choice) {
  const auto counted = [](std::uint32_t waves, bool two) {
    if (waves > 1) return std::format("{} waves", waves);
    return std::string(two ? "1 wave with layers two by two" : "1 wave");
  };
  std::string line;
  for (std::size_t k = 0; k < choice.times.size(); ++k)
    line += std::format("{} in {:.2f} ms, ", counted(choice.times[k].waves, k > 0), choice.times[k].ms);
  if (choice.whole_db > 0.0)
    line += std::format("the fastest at {:.1f} dB against the float computation, the first at {:.1f} dB, ",
                        choice.waves_db, choice.whole_db);
  if (choice.given_back > 0)
    line += std::format("{} layers given back: {:.1f} dB in {:.2f} ms, ", choice.given_back, choice.kept_db,
                        choice.kept_ms);
  return line + std::format("{} kept", counted(choice.kept.waves, std::ranges::any_of(choice.kept.choices,
                                                                                      detail::of_two_nodes)));
}

}  // namespace kirari::gpu::vk::net
