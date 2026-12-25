// Where a run of layers is cut into chains, and in how many waves each goes (net/wave_cut.h), without the
// device: the chains share the run, and what the waves of each keep holds in the cache; an image that the
// cache holds stays whole, and so do the layers when it holds nothing.
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/backend/net/wave_cut.h"
#include "gpu/vulkan/backend/net/waves.h"

using namespace kirari::gpu::vk::net;

namespace {

// Those of 960 pixels of 64 channels in halves.
constexpr std::uint64_t kRow = 960U * 64U * 2U;
constexpr std::uint32_t kUnits = 58;

CutLayer cut_layer(std::uint32_t writes, std::vector<WaveLayer::Read> reads) {
  CutLayer layer{.layer = {.reads = std::move(reads), .writes = writes},
                 .last_reader = 0,
                 .row = kRow,
                 .launches = 1,
                 .tiles = 60,
                 .cycles = 2400.0};
  layer.read_rows.assign(layer.layer.reads.size(), kRow);
  return layer;
}

std::uint32_t below(std::mt19937& draw, std::size_t end) {
  return static_cast<std::uint32_t>(draw() % end);
}

// So many layers, tensor 0 before them; each reads the one before, and one in three an earlier one as well,
// whose place it may take. One in five has two launches.
std::vector<CutLayer> drawn_run(std::size_t count, std::mt19937& draw) {
  std::vector<CutLayer> run;
  for (std::uint32_t i = 0; i < count; ++i) {
    std::vector<WaveLayer::Read> reads{{.tensor = i, .radius = below(draw, 2)}};
    if (i > 0 && below(draw, 3) == 0)
      reads.push_back({.tensor = below(draw, i), .radius = 0, .in_place = true});
    for (const WaveLayer::Read& r : reads)
      if (r.tensor > 0) run[r.tensor - 1].last_reader = i;
    run.push_back(cut_layer(i + 1, std::move(reads)));
    run.back().launches = below(draw, 5) == 0 ? 2 : 1;
  }
  // Read after the run.
  run.back().layer.whole = true;
  run.back().last_reader = count;
  return run;
}

// What these waves keep in the cache: a band of every tensor stored whole that the chain reads or writes, and
// the rings.
std::uint64_t kept(std::span<const WaveLayer> chain, const WavePlan& plan) {
  std::set<std::uint32_t> inside;
  std::set<std::uint32_t> outside;
  for (const WaveLayer& l : chain) (l.whole ? outside : inside).insert(l.writes);
  for (const WaveLayer& l : chain)
    for (const WaveLayer::Read& r : l.reads)
      if (!inside.contains(r.tensor)) outside.insert(r.tensor);
  std::uint64_t rows = std::uint64_t{plan.band} * outside.size();
  for (const std::uint32_t ring : plan.rings) rows += ring;
  return rows * kRow;
}

}  // namespace

TEST_CASE("Waves: the chains of a run share it, and hold in the cache", "[vk_backend][waves][no_device]") {
  std::mt19937 draw(7);
  std::size_t in_waves = 0;
  for (int k = 0; k < 40; ++k) {
    const std::vector<CutLayer> run = drawn_run(2 + below(draw, 14), draw);
    const std::uint32_t height = 540 + (4 * below(draw, 9));
    for (const std::uint64_t mib : {8U, 24U, 72U, 208U}) {
      const WaveCard card{.cache = mib << 20U, .units = kUnits};
      INFO("run " << k << " of " << run.size() << " layers, " << height << " rows, " << mib << " MiB");
      std::size_t next = 0;
      for (const WaveChain& c : cut_in_chains(run, height, card)) {
        CHECK(c.first == next);
        REQUIRE(c.last > c.first);
        next = c.last;
        if (c.waves == 1) continue;
        ++in_waves;
        const std::vector<WaveLayer> chain = chain_of(run, c.first, c.last);
        const std::optional<WavePlan> plan = plan_waves(chain, height, c.waves);
        REQUIRE(plan);
        CHECK(kept(chain, *plan) <= card.cache);
      }
      CHECK(next == run.size());
    }
  }
  CHECK(in_waves > 100U);
}

TEST_CASE("Waves: no more than the cache asks for", "[vk_backend][waves][no_device]") {
  std::mt19937 draw(11);
  const std::vector<CutLayer> run = drawn_run(6, draw);
  const auto cut = [&](std::uint32_t height, std::uint64_t cache) {
    return cut_in_chains(run, height, {.cache = cache, .units = kUnits});
  };
  // All these tensors at once: the images stay whole, layer after layer.
  const std::uint64_t all = 540U * kRow * (run.size() + 1);
  CHECK(cut(540, all) == std::vector<WaveChain>{{.first = 0, .last = 6, .waves = 1}});
  // Not even a band of one of them.
  for (const WaveChain& c : cut(540, 1)) {
    CHECK(c.last == c.first + 1);
    CHECK(c.waves == 1U);
  }
  // Too few rows for two waves.
  for (const WaveChain& c : cut(4, 1)) CHECK(c.waves == 1U);
  CHECK(cut_in_chains({}, 540, {.cache = all, .units = kUnits}).empty());
}

TEST_CASE("Waves: a layer that another chain reads is whole in its own", "[vk_backend][waves][no_device]") {
  std::vector<CutLayer> run{cut_layer(1, {{.tensor = 0, .radius = 1}}),
                            cut_layer(2, {{.tensor = 1, .radius = 1}}),
                            cut_layer(3, {{.tensor = 2, .radius = 1}, {.tensor = 1}})};
  run[0].last_reader = 2;
  run[1].last_reader = 2;
  run[2].last_reader = 3;
  const auto whole = [&](std::size_t first, std::size_t last) {
    std::vector<bool> out;
    for (const WaveLayer& l : chain_of(run, first, last)) out.push_back(l.whole);
    return out;
  };
  CHECK(whole(0, 3) == std::vector<bool>{false, false, true});
  CHECK(whole(0, 2) == std::vector<bool>{true, true});
  CHECK(whole(1, 3) == std::vector<bool>{false, true});
}
