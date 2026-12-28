// The waves of a lowered program; the contract is in wave_program.h.
#include "gpu/vulkan/backend/net/wave_program.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <utility>

#include "gpu/vulkan/backend/net/lower_detail.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace {

// --- The chain ---

// The longest run of dispatches that follow each other in the program and compute rows of the same size on
// images of the same height; an output that is always whole may have others.
std::span<const BandDispatch> longest_chain(std::span<const BandDispatch> bands) {
  std::span<const BandDispatch> best;
  for (std::size_t first = 0; first < bands.size();) {
    std::size_t last = first + 1;
    while (last < bands.size() && bands[last].dispatch == bands[last - 1].dispatch + 1 &&
           bands[last].height == bands[first].height &&
           (bands[last].row_bytes == 0 || bands[last].row_bytes == bands[first].row_bytes))
      ++last;
    if (last - first > best.size()) best = bands.subspan(first, last - first);
    first = last;
  }
  return best;
}

// Whether something else than the nodes of the chain reads a tensor, or it shares its place with another one
// that is written.
bool read_outside(const lower::Graph& graph, const Program& program, std::span<const BandDispatch> chain,
                  lower::TensorId id) {
  const std::uint32_t first = program.dispatches[chain.front().dispatch].node;
  const std::uint32_t last = chain.back().last_node;
  const auto shares = [&](lower::TensorId other) {
    return program.aliases[other].parent == id &&
           !std::ranges::contains(chain, other, &BandDispatch::unwritten);
  };
  if (lower::is_graph_output(graph, id)) return true;
  if (!program.aliases.empty() &&
      (program.aliases[id].parent != lower::kNoTensor ||
       std::ranges::any_of(std::views::iota(std::size_t{0}, program.aliases.size()),
                           [&](std::size_t other) { return shares(static_cast<lower::TensorId>(other)); })))
    return true;
  for (std::size_t n = 0; n < graph.nodes.size(); ++n)
    if ((n < first || n > last) && std::ranges::contains(graph.nodes[n].inputs, id)) return true;
  return false;
}

std::vector<WaveLayer> layers_of(const lower::Graph& graph, const Program& program,
                                 std::span<const BandDispatch> chain) {
  std::vector<WaveLayer> layers;
  for (const BandDispatch& band : chain) {
    WaveLayer layer{.writes = band.output.tensor,
                    .whole = band.row_bytes == 0 || read_outside(graph, program, chain, band.output.tensor)};
    for (const BandDispatch::Side& source : band.sources)
      if (source.tensor != lower::kNoTensor)
        layer.reads.push_back(
            {.tensor = source.tensor, .radius = source.radius, .in_place = source.in_place});
    layers.push_back(std::move(layer));
  }
  return layers;
}

// --- A layer in a wave ---

// Where the chain keeps a tensor: the ring, and in store its rows there. Whole: written before the chain, or
// read after it.
std::uint32_t place_of(const WavePlan& plan, std::span<const BandDispatch> chain, lower::TensorId id,
                       RowStore& store) {
  for (std::size_t i = 0; i < chain.size(); ++i) {
    const WavePlace& at = plan.places[i];
    if (chain[i].output.tensor != id || at.ring == WavePlace::kWhole) continue;
    store.rows = plan.rings[at.ring];
    const std::int64_t place = at.shift % std::int64_t{store.rows};
    store.place = static_cast<std::uint32_t>(place < 0 ? place + store.rows : place);
    return at.ring;
  }
  return WavePlace::kWhole;
}

Dispatch in_wave(const WavePlan& plan, std::span<const BandDispatch> chain, std::size_t layer,
                 std::uint32_t wave, Dispatch dispatch) {
  const BandDispatch& band = chain[layer];
  BandPush push = band.push;
  const WaveRows rows = plan.rows(wave, layer);
  push.from = rows.from;
  push.to = rows.to;
  const auto take = [&](const BandDispatch::Side& side, RowStore& store) {
    const std::uint32_t ring = place_of(plan, chain, side.tensor, store);
    if (ring != WavePlace::kWhole)
      dispatch.bindings[side.binding] = {.kind = BindingKind::Ring, .index = ring};
    return ring;
  };
  const std::uint32_t output = take(band.output, push.output);
  for (std::size_t k = 0; k < band.sources.size(); ++k) {
    if (band.sources[k].tensor == lower::kNoTensor) continue;
    const std::uint32_t source = take(band.sources[k], push.sources[k]);
    if (band.in_place_constant && band.sources[k].in_place && source == output && output != WavePlace::kWhole)
      dispatch.constants[*band.in_place_constant] = 1;
  }
  dispatch.push = push.words();
  if (band.group_rows > 0) {
    const std::uint32_t down = std::max(detail::div_up(rows.to - rows.from, band.group_rows), 1U);
    if (band.teams > 1)
      dispatch.groups[0] = detail::div_up(down * band.across, band.teams);
    else
      dispatch.groups[1] = down;
  }
  return dispatch;
}

// Adds a group to those of a program, in one with those that it crosses.
void add_together(std::vector<lower::Together>& groups, lower::Together group) {
  const auto taken = [&](const lower::Together& other) {
    if (other.last < group.first || group.last < other.first) return false;
    group.first = std::min(group.first, other.first);
    group.last = std::max(group.last, other.last);
    group.elsewhere.insert(group.elsewhere.end(), other.elsewhere.begin(), other.elsewhere.end());
    return true;
  };
  while (std::erase_if(groups, taken) > 0) {
  }
  groups.push_back(std::move(group));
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
                           .last = chain.back().last_node};
  for (std::size_t i = 0; i < chain.size(); ++i)
    if (plan->places[i].ring != WavePlace::kWhole) together.elsewhere.push_back(chain[i].output.tensor);

  const auto at =
      program.dispatches.erase(program.dispatches.begin() + first, program.dispatches.begin() + end);
  program.dispatches.insert(at, std::make_move_iterator(turns.begin()), std::make_move_iterator(turns.end()));
  add_together(program.together, std::move(together));
  for (const std::uint32_t rows : plan->rings)
    program.rings.push_back(std::uint64_t{rows} * chain.front().row_bytes);
  return true;
}

}  // namespace kirari::gpu::vk::net
