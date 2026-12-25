// The waves of a lowered program; the contract is in wave_program.h.
#include "gpu/vulkan/backend/net/wave_program.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <utility>

#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace {

// --- The chain ---

// The longest run of dispatches that follow each other in the program and compute rows of the same size on
// images of the same height.
std::span<const BandDispatch> longest_chain(std::span<const BandDispatch> bands) {
  std::span<const BandDispatch> best;
  for (std::size_t first = 0; first < bands.size();) {
    std::size_t last = first + 1;
    while (last < bands.size() && bands[last].dispatch == bands[last - 1].dispatch + 1 &&
           bands[last].height == bands[first].height && bands[last].row_bytes == bands[first].row_bytes)
      ++last;
    if (last - first > best.size()) best = bands.subspan(first, last - first);
    first = last;
  }
  return best;
}

// Whether something else than the nodes from first to last reads a tensor, or it shares its place with
// another one.
bool read_outside(const lower::Graph& graph, const Program& program, lower::TensorId id, std::uint32_t first,
                  std::uint32_t last) {
  if (lower::is_graph_output(graph, id)) return true;
  if (!program.aliases.empty() &&
      (program.aliases[id].parent != lower::kNoTensor ||
       std::ranges::any_of(program.aliases, [id](const lower::Alias& a) { return a.parent == id; })))
    return true;
  for (std::size_t n = 0; n < graph.nodes.size(); ++n)
    if ((n < first || n > last) && std::ranges::contains(graph.nodes[n].inputs, id)) return true;
  return false;
}

std::vector<WaveLayer> layers_of(const lower::Graph& graph, const Program& program,
                                 std::span<const BandDispatch> chain) {
  const std::uint32_t first = program.dispatches[chain.front().dispatch].node;
  const std::uint32_t last = program.dispatches[chain.back().dispatch].node;
  std::vector<WaveLayer> layers;
  for (const BandDispatch& band : chain) {
    WaveLayer layer{.reads = {{.tensor = band.source.tensor, .radius = band.radius}},
                    .writes = band.output.tensor,
                    .whole = read_outside(graph, program, band.output.tensor, first, last)};
    if (band.residual.tensor != lower::kNoTensor)
      layer.reads.push_back({.tensor = band.residual.tensor, .in_place = true});
    layers.push_back(std::move(layer));
  }
  return layers;
}

// --- A layer in a wave ---

struct Placed {
  std::uint32_t ring = WavePlace::kWhole;
  RowStore rows;
};

// Where the chain keeps a tensor; whole: written before the chain, or read after it.
Placed place_of(const WavePlan& plan, std::span<const BandDispatch> chain, lower::TensorId id) {
  for (std::size_t i = 0; i < chain.size(); ++i) {
    if (chain[i].output.tensor != id || plan.places[i].ring == WavePlace::kWhole) continue;
    const std::uint32_t rows = plan.rings[plan.places[i].ring];
    const std::int64_t place = plan.places[i].shift % std::int64_t{rows};
    return {.ring = plan.places[i].ring,
            .rows = {.rows = rows, .place = static_cast<std::uint32_t>(place < 0 ? place + rows : place)}};
  }
  return {.rows = {.rows = plan.height}};
}

Dispatch in_wave(const WavePlan& plan, std::span<const BandDispatch> chain, std::size_t layer,
                 std::uint32_t wave, Dispatch dispatch) {
  const BandDispatch& band = chain[layer];
  BandPush push = band.push;
  const WaveRows rows = plan.rows(wave, layer);
  push.from = rows.from;
  push.to = rows.to;
  const auto take = [&](const BandDispatch::Side& side, RowStore& store) {
    if (side.tensor == lower::kNoTensor) return Placed{};
    const Placed placed = place_of(plan, chain, side.tensor);
    if (placed.ring != WavePlace::kWhole)
      dispatch.bindings[side.binding] = {.kind = BindingKind::Ring, .index = placed.ring};
    store = placed.rows;
    return placed;
  };
  take(band.source, push.source);
  const Placed residual = take(band.residual, push.residual);
  const Placed output = take(band.output, push.output);
  if (output.ring != WavePlace::kWhole && residual.ring == output.ring)
    dispatch.constants[band.in_place_constant] = 1;
  dispatch.push = push.words();
  return dispatch;
}

}  // namespace

std::optional<WavePlan> wave_plan(const lower::Graph& graph, const Program& program,
                                  std::span<const BandDispatch> bands, std::uint32_t waves) {
  const std::span<const BandDispatch> chain = longest_chain(bands);
  if (chain.size() < 2) return std::nullopt;
  return plan_waves(layers_of(graph, program, chain), chain.front().height, waves);
}

bool run_in_waves(const lower::Graph& graph, std::span<const BandDispatch> bands, std::uint32_t waves,
                  Program& program) {
  const std::optional<WavePlan> plan = wave_plan(graph, program, bands, waves);
  if (!plan) return false;
  const std::span<const BandDispatch> chain = longest_chain(bands);
  const auto first = static_cast<std::ptrdiff_t>(chain.front().dispatch);
  const auto end = static_cast<std::ptrdiff_t>(chain.back().dispatch) + 1;

  std::vector<Dispatch> turns;
  for (std::uint32_t w = 0; w < plan->waves; ++w)
    for (std::size_t i = 0; i < chain.size(); ++i)
      turns.push_back(in_wave(*plan, chain, i, w, program.dispatches[chain[i].dispatch]));
  lower::Together together{.first = program.dispatches[chain.front().dispatch].node,
                           .last = program.dispatches[chain.back().dispatch].node};
  for (std::size_t i = 0; i < chain.size(); ++i)
    if (plan->places[i].ring != WavePlace::kWhole) together.elsewhere.push_back(chain[i].output.tensor);

  const auto at =
      program.dispatches.erase(program.dispatches.begin() + first, program.dispatches.begin() + end);
  program.dispatches.insert(at, std::make_move_iterator(turns.begin()), std::make_move_iterator(turns.end()));
  program.together = {std::move(together)};
  for (const std::uint32_t rows : plan->rings)
    program.rings.push_back(std::uint64_t{rows} * chain.front().row_bytes);
  return true;
}

}  // namespace kirari::gpu::vk::net
