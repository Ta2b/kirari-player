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

#include "gpu/vulkan/backend/net/conv_relay.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/buffer.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace {

// Of SPAN at 1080p, 540 rows: bands of 180 to 44 rows.
constexpr std::array<std::uint32_t, 7> kWaveCounts{3, 4, 5, 6, 7, 9, 12};

// The choices with a kernel that runs by bands of rows for each layer that has one, and how many have.
struct ByBands {
  std::vector<KernelChoice> choices;
  std::size_t layers = 0;
};
ByBands by_bands(const lower::Graph& graph, std::span<const KernelChoice> choices, const Target& target) {
  ByBands out{.choices = {choices.begin(), choices.end()}};
  for (std::size_t node = 0; node < out.choices.size(); ++node) {
    std::vector<KernelChoice> bands;
    detail::add_relay_candidates(graph, graph.nodes[node], target, bands);
    if (bands.empty()) continue;
    out.choices[node] = std::move(bands.front());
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
    times[k].ms += *ms / 2.0;
  }
  return times;
}

// The waves that the gate refuses, in part: the first of those of partial_trials that passes, kept if it is
// still ahead of the whole images.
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
  if (fastest_waves(*times) == whole.waves) return {};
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
  for (const std::uint32_t waves : kWaveCounts) {
    auto program = lower(graph, bands.choices, target, waves);
    if (program)
      trials.push_back({.waves = waves, .choices = bands.choices, .program = std::move(*program)});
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

std::uint32_t fastest_waves(std::span<const WaveTime> times) {
  constexpr double kTie = 1.01;
  if (times.empty()) return 1;
  const double least = std::ranges::min(times, {}, &WaveTime::ms).ms;
  std::uint32_t waves = 0;
  for (const WaveTime& t : times)
    if (t.ms <= kTie * least && (waves == 0 || t.waves < waves)) waves = t.waves;
  return waves;
}

std::expected<WaveChoice, Refusal> choose_waves(VkContext& context, MemoryAllocator& memory,
                                                PipelineCache& pipelines, const lower::Graph& graph,
                                                const Target& target, std::vector<WaveTrial> trials,
                                                bool strict, const std::stop_token& stop) {
  const Bench bench{context, memory, pipelines, graph, target, stop};
  auto times = time_waves(bench, trials);
  if (!times) return std::unexpected(times.error());
  WaveChoice choice{.times = std::move(*times)};
  const auto fastest = std::ranges::find(trials, fastest_waves(choice.times), &WaveTrial::waves);
  if (fastest == trials.begin()) {
    choice.kept = std::move(trials.front());
    return choice;
  }
  const auto db =
      program_fidelity(context, memory, pipelines, graph, target, {trials.front().program, fastest->program});
  if (!db) return std::unexpected(db.error());
  choice.whole_db = db->front();
  choice.waves_db = db->back();
  if (passes_gate(choice.whole_db, choice.waves_db, strict)) {
    choice.kept = std::move(*fastest);
    return choice;
  }
  if (auto ok = give_back(bench, trials.front(), *fastest, strict, choice); !ok)
    return std::unexpected(ok.error());
  if (choice.given_back == 0) choice.kept = std::move(trials.front());
  return choice;
}

std::string waves_line(const WaveChoice& choice) {
  const auto counted = [](std::uint32_t waves) {
    return std::format("{} {}", waves, waves == 1 ? "wave" : "waves");
  };
  std::string line;
  for (const WaveTime& t : choice.times) line += std::format("{} in {:.2f} ms, ", counted(t.waves), t.ms);
  if (choice.whole_db > 0.0)
    line += std::format("the fastest at {:.1f} dB against the float computation, 1 wave at {:.1f} dB, ",
                        choice.waves_db, choice.whole_db);
  if (choice.given_back > 0)
    line += std::format("{} layers given back: {:.1f} dB in {:.2f} ms, ", choice.given_back, choice.kept_db,
                        choice.kept_ms);
  return line + std::format("{} kept", counted(choice.kept.waves));
}

}  // namespace kirari::gpu::vk::net
