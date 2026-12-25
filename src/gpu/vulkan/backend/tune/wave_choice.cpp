// The waves of a network, by the clock; the contract is in wave_choice.h.
#include "gpu/vulkan/backend/tune/wave_choice.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <format>
#include <functional>
#include <limits>
#include <numeric>
#include <utility>

#include "gpu/vulkan/backend/net/conv_ends.h"
#include "gpu/vulkan/backend/net/conv_relay.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/buffer.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace {

// In MiB, for the cards from 96 MB of cache to 3: on a card of 48 MB, the fastest waves are those planned for
// 104.
constexpr std::array<std::uint64_t, 10> kCaches{208, 144, 104, 72, 50, 35, 24, 16, 10, 6};

// A trial that takes this many times the fastest is not timed again.
constexpr double kFar = 1.1;

// The choices with the kernels that take two nodes in, then with every kernel that runs by bands of rows, for
// each layer that has one, and how many have.
struct BandChoices {
  std::vector<KernelChoice> ends;
  std::vector<KernelChoice> all;
  std::size_t layers = 0;
};
BandChoices band_choices(const lower::Graph& graph, std::span<const KernelChoice> choices,
                         const Target& target) {
  BandChoices out{.ends = {choices.begin(), choices.end()}, .all = {choices.begin(), choices.end()}};
  lower::GraphIndex nodes(graph);
  for (std::size_t node = 0; node < choices.size(); ++node) {
    std::vector<KernelChoice> bands;
    detail::add_relay_candidates(graph, graph.nodes[node], target, bands);
    if (const auto layer = detail::ends_layer(graph, nodes, node, target)) {
      bands.push_back(detail::ends_choice(*layer, node));
      out.ends[node] = bands.back();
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

  std::vector<WaveTime> times;
  times.reserve(trials.size());
  for (const WaveTrial& t : trials) times.push_back({.cache = t.cache});
  double least = std::numeric_limits<double>::max();
  for (std::size_t turn = 0; turn < 2 * trials.size(); ++turn) {
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "build stopped while waves were timed");
    const bool again = turn >= trials.size();
    const std::size_t k = again ? (2 * trials.size()) - 1 - turn : turn;
    if (again && times[k].ms > kFar * least) continue;
    // One engine at a time: each has an arena of its own.
    auto engine = NetEngine::create(context, memory, pipelines, graph, trials[k].program);
    if (!engine) return std::unexpected(engine.error());
    auto recording = (*engine)->recording(in_views, out_views);
    if (!recording) return std::unexpected(recording.error());
    const auto ms = shortest_run(context, **recording);
    if (!ms) return std::unexpected(ms.error());
    times[k].ms = again ? (times[k].ms + *ms) / 2.0 : *ms;
    if (!again) least = std::min(least, *ms);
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
  const auto passing =
      std::ranges::find_if(*db, [&](double d) { return passes_gate(choice.whole_db, d, strict); });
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
  const BandChoices bands = band_choices(graph, choices, target);
  if (bands.layers < 2) return trials;
  auto whole = lower(graph, choices, target);
  if (!whole) return std::unexpected(whole.error());
  trials.push_back({.choices = {choices.begin(), choices.end()}, .program = std::move(*whole)});
  if (bands.ends != trials.front().choices) {
    auto program = lower(graph, bands.ends, target);
    if (!program) return std::unexpected(program.error());
    trials.push_back({.choices = bands.ends, .program = std::move(*program)});
  }
  const auto by_bands = lower_by_bands(graph, bands.all, target);
  if (!by_bands) return std::unexpected(by_bands.error());
  for (const std::uint64_t mebibytes : kCaches) {
    const std::uint64_t cache = mebibytes << 20U;
    auto program = in_waves(graph, *by_bands, cut_for(target, cache));
    if (!program) {
      if (program.error().code != RefusalCode::InputMismatch) return std::unexpected(program.error());
      continue;
    }
    if (program->dispatches != trials.back().program.dispatches)
      trials.push_back({.cache = cache, .choices = bands.all, .program = std::move(*program)});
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
    auto program = lower(graph, set.choices, target, waves.cache);
    if (program)
      trials.push_back(
          {.cache = waves.cache, .choices = std::move(set.choices), .program = std::move(*program)});
    else if (program.error().code != RefusalCode::InputMismatch)
      return std::unexpected(program.error());
  }
  return trials;
}

std::size_t fastest_trial(std::span<const WaveTime> times) {
  constexpr double kTie = 1.01;
  if (times.empty()) return 0;
  const auto least = std::ranges::min_element(times, {}, &WaveTime::ms);
  const auto whole = std::ranges::find_if(
      times, [&](const WaveTime& t) { return t.cache == 0 && t.ms <= kTie * least->ms; });
  return static_cast<std::size_t>((whole != times.end() ? whole : least) - times.begin());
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
  if (passes_gate(choice.whole_db, choice.waves_db, strict)) {
    choice.kept = std::move(fastest);
    return choice;
  }
  if (auto ok = give_back(bench, trials.front(), fastest, strict, choice); !ok)
    return std::unexpected(ok.error());
  if (choice.given_back == 0) choice.kept = std::move(trials.front());
  return choice;
}

std::string waves_line(const WaveChoice& choice) {
  const auto named = [](std::uint64_t cache, bool ends) {
    if (cache > 0) return std::format("waves for {} MiB", cache >> 20U);
    return std::string(ends ? "whole layers with the image read at both ends" : "whole layers");
  };
  std::string line;
  for (std::size_t k = 0; k < choice.times.size(); ++k)
    line += std::format("{} {:.2f} ms, ", named(choice.times[k].cache, k > 0), choice.times[k].ms);
  if (choice.whole_db > 0.0)
    line += std::format("the fastest at {:.1f} dB against the float computation, the first at {:.1f} dB, ",
                        choice.waves_db, choice.whole_db);
  if (choice.given_back > 0)
    line += std::format("{} layers given back: {:.1f} dB in {:.2f} ms, ", choice.given_back, choice.kept_db,
                        choice.kept_ms);
  return line + std::format("{} kept", named(choice.kept.cache,
                                             std::ranges::any_of(choice.kept.choices, detail::ends_kernel)));
}

}  // namespace kirari::gpu::vk::net
