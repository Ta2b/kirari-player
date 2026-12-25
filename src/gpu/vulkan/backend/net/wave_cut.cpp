// The cut of a network into chains; the contract is in wave_cut.h.
#include "gpu/vulkan/backend/net/wave_cut.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace kirari::gpu::vk::net {
namespace {

// --- The card ---

// In cycles of its units. A dispatch waits for the one before, then brings the weights to the registers.
constexpr double kStart = 12800.0;
// The memory of a GeForce RTX 40, for each unit and cycle.
constexpr double kMemoryBytes = 3.0;
// The memory works while the units do, but for this part of the shorter of the two.
constexpr double kApart = 0.5;

// Beyond this many times the best time of a chain, no more waves are tried.
constexpr double kPast = 1.1;

// Some rows of a layer, for so many bytes that go to the memory or come from it.
double layer_time(const CutLayer& layer, std::uint32_t rows, double moved, const WaveCard& card) {
  if (rows == 0) return 0.0;
  const std::uint64_t tiles = std::uint64_t{(rows + kBandCell - 1) / kBandCell} * layer.tiles;
  const auto longest = static_cast<double>((tiles + card.units - 1) / card.units);
  const double work = layer.launches * (kStart + (longest * layer.cycles));
  const double memory = moved / (kMemoryBytes * card.units);
  return std::max(work, memory) + (kApart * std::min(work, memory));
}

// --- A chain ---

// The bytes of a row of the whole tensors that each layer is the first of the chain to read or to write;
// those after it find them in the cache.
std::vector<std::uint64_t> moved_rows(std::span<const CutLayer> layers, std::span<const WaveLayer> chain) {
  std::vector<std::uint64_t> moved(chain.size(), 0);
  std::vector<std::uint32_t> met;
  const auto meet = [&](std::size_t i, std::uint32_t tensor, std::uint64_t row) {
    if (std::ranges::contains(met, tensor)) return;
    met.push_back(tensor);
    moved[i] += row;
  };
  for (std::size_t i = 0; i < chain.size(); ++i) {
    for (std::size_t r = 0; r < chain[i].reads.size(); ++r)
      meet(i, chain[i].reads[r].tensor, layers[i].read_rows[r]);
    if (chain[i].whole)
      meet(i, chain[i].writes, layers[i].row);
    else
      met.push_back(chain[i].writes);
  }
  return moved;
}

struct Timed {
  std::uint32_t waves = 0;  // 0: no number of them holds in the cache
  double time = std::numeric_limits<double>::max();
};

// The best number of waves of a chain. A single layer may also go to the memory for all it reads and writes.
Timed best_waves(std::span<const CutLayer> layers, std::span<const WaveLayer> chain, std::uint32_t height,
                 const WaveCard& card) {
  Timed best;
  const std::vector<std::uint64_t> moved = moved_rows(layers, chain);
  std::uint64_t streams = 0;
  for (const std::uint64_t row : moved) streams += row;
  std::uint64_t ring_row = 0;
  for (std::size_t i = 0; i < chain.size(); ++i)
    if (!chain[i].whole) ring_row = std::max(ring_row, layers[i].row);
  const auto rings = static_cast<std::uint64_t>(std::ranges::count(chain, false, &WaveLayer::whole));

  const auto timed = [&](std::uint32_t waves, std::uint32_t band, bool cached) {
    double time = 0.0;
    for (std::size_t i = 0; i < chain.size(); ++i) {
      // The launches after the first one read the output again.
      const std::uint64_t again = cached ? 0 : 2 * (layers[i].launches - 1) * layers[i].row;
      const auto of = [&](std::uint32_t rows) {
        return layer_time(layers[i], rows, static_cast<double>(rows * (moved[i] + again)), card);
      };
      time += ((waves - 1) * of(band)) + of(height - std::min(height, (waves - 1) * band));
    }
    if (time < best.time) best = {.waves = waves, .time = time};
    return time;
  };
  // Small images stay there whole.
  if (height * (streams + (rings * ring_row)) <= card.cache)
    timed(1, height, true);
  else if (chain.size() == 1)
    timed(1, height, false);
  std::uint32_t band = height;
  for (std::uint32_t waves = 2; waves * kBandCell <= height; ++waves) {
    const std::optional<WavePlan> plan = plan_waves(chain, height, waves);
    if (!plan || plan->band == band) continue;
    band = plan->band;
    std::uint64_t held = band * streams;
    for (const std::uint32_t rows : plan->rings) held += rows * ring_row;
    if (held > card.cache) continue;
    // Once they hold in the cache, more waves only bring more starts, but for the tiles that the units share.
    if (timed(waves, band, true) > kPast * best.time) break;
  }
  return best;
}

}  // namespace

std::vector<WaveLayer> chain_of(std::span<const CutLayer> run, std::size_t first, std::size_t last) {
  std::vector<WaveLayer> chain;
  for (const CutLayer& l : run.subspan(first, last - first)) {
    chain.push_back(l.layer);
    chain.back().whole = l.layer.whole || l.last_reader >= last;
  }
  return chain;
}

std::vector<WaveChain> cut_in_chains(std::span<const CutLayer> run, std::uint32_t height,
                                     const WaveCard& card) {
  struct Best {
    double time = std::numeric_limits<double>::max();
    std::size_t first = 0;
    std::uint32_t waves = 1;
  };
  std::vector<Best> best(run.size() + 1);
  best[0].time = 0.0;
  for (std::size_t last = 1; last <= run.size(); ++last)
    for (std::size_t first = last; first-- > 0;) {
      const Timed chain =
          best_waves(run.subspan(first, last - first), chain_of(run, first, last), height, card);
      if (chain.waves == 0) continue;
      const double time = best[first].time + chain.time;
      if (time < best[last].time) best[last] = {.time = time, .first = first, .waves = chain.waves};
    }
  std::vector<WaveChain> chains;
  for (std::size_t last = run.size(); last > 0; last = best[last].first)
    chains.push_back({.first = best[last].first, .last = last, .waves = best[last].waves});
  std::ranges::reverse(chains);
  return chains;
}

}  // namespace kirari::gpu::vk::net
