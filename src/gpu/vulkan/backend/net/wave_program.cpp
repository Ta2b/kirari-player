// The waves of a lowered program; the contract is in wave_program.h.
#include "gpu/vulkan/backend/net/wave_program.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <utility>
#include <vector>

#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace {

// --- The runs ---

// The dispatches of a layer, one after the other in the program.
using Launches = std::span<const BandDispatch>;

std::vector<Launches> layers_of(const Program& program, std::span<const BandDispatch> bands) {
  std::vector<Launches> layers;
  for (std::size_t first = 0; first < bands.size();) {
    std::size_t last = first + 1;
    while (last < bands.size() &&
           program.dispatches[bands[last].dispatch].node == program.dispatches[bands[first].dispatch].node)
      ++last;
    layers.push_back(bands.subspan(first, last - first));
    first = last;
  }
  return layers;
}

// The first of these layers that follow each other in the program and compute as many rows, of as many bytes
// unless their output is always whole.
std::span<const Launches> first_run(std::span<const Launches> layers) {
  std::uint32_t row = 0;
  std::size_t n = 0;
  for (; n < layers.size(); ++n) {
    const BandDispatch& band = layers[n].front();
    if (n > 0 && band.dispatch != layers[n - 1].back().dispatch + 1) break;
    if (band.height != layers[0].front().height) break;
    if (band.row_bytes == 0) continue;
    if (row != 0 && band.row_bytes != row) break;
    row = band.row_bytes;
  }
  return layers.first(n);
}

// Whether a tensor has to be stored whole, whoever reads it: an output of the graph, or in the place of
// another one.
bool kept_whole(const lower::Graph& graph, const Program& program, lower::TensorId id) {
  if (lower::is_graph_output(graph, id)) return true;
  return !program.aliases.empty() &&
         (program.aliases[id].parent != lower::kNoTensor ||
          std::ranges::any_of(program.aliases, [id](const lower::Alias& a) { return a.parent == id; }));
}

std::vector<CutLayer> cut_layers(const lower::Graph& graph, const Program& program,
                                 std::span<const Launches> run) {
  std::vector<std::uint32_t> nodes;
  for (const Launches& l : run) nodes.push_back(program.dispatches[l.front().dispatch].node);
  // Of the layer that computes a node: a layer may compute the one before its own as well (net/conv_ends.h).
  const auto rank_of = [&](std::size_t node) {
    return static_cast<std::size_t>(std::ranges::lower_bound(nodes, node) - nodes.begin());
  };
  std::vector<CutLayer> layers;
  for (std::size_t i = 0; i < run.size(); ++i) {
    const BandDispatch& band = run[i].front();
    const lower::TensorId output = band.output.tensor;
    const auto row_of = [&](lower::TensorId id) {
      return lower::storage_bytes(graph.tensors[id]) / band.height;
    };
    CutLayer& layer = layers.emplace_back(CutLayer{
        .layer = {.writes = output, .whole = band.row_bytes == 0 || kept_whole(graph, program, output)},
        .last_reader = i,
        .row = row_of(output),
        .launches = static_cast<std::uint32_t>(run[i].size()),
        .tiles = band.tiles,
        .cycles = band.cycles});
    // The launches after the first one read other slices of the same input.
    for (const BandDispatch::Side& source : band.sources) {
      if (source.tensor == lower::kNoTensor) continue;
      layer.layer.reads.push_back(
          {.tensor = source.tensor, .radius = source.radius, .in_place = source.in_place});
      layer.read_rows.push_back(row_of(source.tensor));
    }
    for (std::size_t n = nodes[i] + 1; n < graph.nodes.size(); ++n) {
      if (!std::ranges::contains(graph.nodes[n].inputs, output)) continue;
      layer.last_reader = std::max(layer.last_reader, rank_of(n));
    }
    if (layer.last_reader == run.size()) layer.layer.whole = true;
  }
  return layers;
}

// --- A layer in a wave ---

// Where the chain keeps a tensor: the ring, and in store its rows there. Whole: written before the chain, or
// read after it.
std::uint32_t place_of(const WavePlan& plan, std::span<const Launches> chain, lower::TensorId id,
                       RowStore& store) {
  for (std::size_t i = 0; i < chain.size(); ++i) {
    const WavePlace& at = plan.places[i];
    if (chain[i].front().output.tensor != id || at.ring == WavePlace::kWhole) continue;
    store.rows = plan.rings[at.ring];
    const std::int64_t place = at.shift % std::int64_t{store.rows};
    store.place = static_cast<std::uint32_t>(place < 0 ? place + store.rows : place);
    return at.ring;
  }
  return WavePlace::kWhole;
}

Dispatch in_wave(const WavePlan& plan, std::span<const Launches> chain, const BandDispatch& band,
                 WaveRows rows, Dispatch dispatch) {
  BandPush push = band.push;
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
    if (band.sources[k].in_place && source == output && output != WavePlace::kWhole)
      dispatch.constants[band.in_place_constant] = 1;
  }
  dispatch.push = push.words();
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

std::size_t run_in_waves(const lower::Graph& graph, std::span<const BandDispatch> bands, const WaveCut& cut,
                         Program& program) {
  std::size_t chains = 0;
  std::vector<Dispatch> turns;
  std::size_t taken = 0;  // dispatches of the program that turns has
  const auto take_until = [&](std::size_t end) {
    for (; taken < end; ++taken) turns.push_back(program.dispatches[taken]);
  };
  const std::vector<Launches> all = layers_of(program, bands);
  for (std::span<const Launches> rest = all; !rest.empty();) {
    const std::span<const Launches> run = first_run(rest);
    rest = rest.subspan(run.size());
    const std::vector<CutLayer> layers = cut_layers(graph, program, run);
    const std::uint32_t height = run.front().front().height;
    for (const WaveChain& part : cut(layers, height)) {
      const std::optional<WavePlan> plan =
          plan_waves(chain_of(layers, part.first, part.last), height, part.waves);
      if (!plan) continue;
      const std::span<const Launches> chain = run.subspan(part.first, part.last - part.first);
      take_until(chain.front().front().dispatch);
      for (std::uint32_t w = 0; w < plan->waves; ++w)
        for (std::size_t i = 0; i < chain.size(); ++i)
          for (const BandDispatch& band : chain[i])
            turns.push_back(in_wave(*plan, chain, band, plan->rows(w, i), program.dispatches[band.dispatch]));
      taken = chain.back().back().dispatch + 1;

      lower::Together together{.first = program.dispatches[chain.front().front().dispatch].node,
                               .last = program.dispatches[chain.back().back().dispatch].node};
      program.rings.resize(std::max(program.rings.size(), plan->rings.size()), 0);
      for (std::size_t i = 0; i < chain.size(); ++i) {
        const std::uint32_t ring = plan->places[i].ring;
        if (ring == WavePlace::kWhole) continue;
        const BandDispatch& band = chain[i].front();
        together.elsewhere.push_back(band.output.tensor);
        program.rings[ring] =
            std::max(program.rings[ring], std::uint64_t{plan->rings[ring]} * band.row_bytes);
      }
      if (!together.elsewhere.empty()) add_together(program.together, std::move(together));
      ++chains;
    }
  }
  if (chains == 0) return 0;
  take_until(program.dispatches.size());
  program.dispatches = std::move(turns);
  return chains;
}

}  // namespace kirari::gpu::vk::net
