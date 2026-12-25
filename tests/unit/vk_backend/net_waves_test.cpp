// The waves of a chain of layers (net/waves.h) replayed row by row on the host: what each layer reads must
// come from the expected layer, before and after the layer writes its own rows, whatever order its
// invocations run in; every row is written once.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "gpu/vulkan/backend/net/waves.h"

using namespace kirari::gpu::vk::net;

namespace {

// A row of a tensor; tensor −1: never written.
struct Row {
  std::int64_t tensor = -1;
  std::int64_t row = -1;
  friend bool operator==(const Row&, const Row&) = default;
};

class Replay {
 public:
  Replay(const std::vector<WaveLayer>& layers, const WavePlan& plan) : layers_(layers), plan_(plan) {
    for (const std::uint32_t rows : plan.rings) rings_.emplace_back(rows);
    for (std::size_t i = 0; i < layers.size(); ++i) {
      producers_[layers[i].writes] = i;
      written_.push_back(0);
      whole_.emplace_back(plan.places[i].ring == WavePlace::kWhole ? plan.height : 0);
    }
  }

  // The first fault, or nothing.
  std::string run() {
    for (std::uint32_t w = 0; w < plan_.waves; ++w)
      for (std::size_t i = 0; i < layers_.size(); ++i) layer(w, i);
    for (std::size_t i = 0; i < layers_.size(); ++i)
      if (written_[i] != plan_.height) fault(std::format("layer {} stops at row {}", i, written_[i]));
    return fault_;
  }

 private:
  Row& place(std::size_t producer, std::int64_t row) {
    const WavePlace& at = plan_.places[producer];
    if (at.ring == WavePlace::kWhole) return whole_[producer][static_cast<std::size_t>(row)];
    std::vector<Row>& ring = rings_[at.ring];
    const auto rows = static_cast<std::int64_t>(ring.size());
    return ring[static_cast<std::size_t>((((row + at.shift) % rows) + rows) % rows)];
  }

  void reads(std::uint32_t wave, std::size_t i, bool after) {
    const WaveRows rows = plan_.rows(wave, i);
    for (const WaveLayer::Read& read : layers_[i].reads) {
      const auto found = producers_.find(read.tensor);
      if (found == producers_.end() || found->second >= i) continue;  // written before the chain
      const std::size_t p = found->second;
      const std::int64_t last = plan_.height - 1;
      for (std::int64_t y = std::int64_t{rows.from} - read.radius; y < std::int64_t{rows.to} + read.radius;
           ++y) {
        const std::int64_t row = std::clamp<std::int64_t>(y, 0, last);
        const Row got = place(p, row);
        const bool replaced = after && read.in_place && got == Row{layers_[i].writes, row};
        if (got != Row{layers_[p].writes, row} && !replaced)
          fault(std::format("wave {}, layer {}{}: row {} of layer {} holds row {} of tensor {}", wave, i,
                            after ? " once written" : "", row, p, got.row, got.tensor));
      }
    }
  }

  void layer(std::uint32_t wave, std::size_t i) {
    const WaveRows rows = plan_.rows(wave, i);
    if (rows.empty()) fault(std::format("wave {}, layer {}: no row", wave, i));
    if (rows.from != written_[i])
      fault(std::format("wave {}, layer {}: rows {} to {} after row {}", wave, i, rows.from, rows.to,
                        written_[i]));
    if (wave > 0 && wave + 1 < plan_.waves && rows.to - rows.from != plan_.band)
      fault(std::format("wave {}, layer {}: {} rows", wave, i, rows.to - rows.from));
    reads(wave, i, false);
    for (std::int64_t y = rows.from; y < rows.to; ++y) place(i, y) = {.tensor = layers_[i].writes, .row = y};
    reads(wave, i, true);
    written_[i] = rows.to;
  }

  void fault(std::string what) {
    if (fault_.empty()) fault_ = std::move(what);
  }

  const std::vector<WaveLayer>& layers_;
  const WavePlan& plan_;
  std::map<std::uint32_t, std::size_t> producers_;
  std::vector<std::vector<Row>> rings_;
  std::vector<std::vector<Row>> whole_;
  std::vector<std::uint32_t> written_;
  std::string fault_;
};

// SPAN's blocks: three 3 × 3, then the product of the third with the residual, in the place of the residual.
// Read again after the blocks: the first output, the last one and the first 3 × 3 of the last block.
std::vector<WaveLayer> span_blocks(std::uint32_t blocks) {
  std::vector<WaveLayer> layers;
  std::uint32_t x = 1000;  // the first convolution, before the blocks
  for (std::uint32_t b = 0; b < blocks; ++b) {
    const std::uint32_t id = 10 * b;
    const bool last = b + 1 == blocks;
    layers.push_back({.reads = {{.tensor = x, .radius = 1}}, .writes = id, .whole = last});
    layers.push_back({.reads = {{.tensor = id, .radius = 1}}, .writes = id + 1});
    layers.push_back({.reads = {{.tensor = id + 1, .radius = 1}}, .writes = id + 2});
    layers.push_back({.reads = {{.tensor = id + 2}, {.tensor = x, .in_place = true}},
                      .writes = id + 3,
                      .whole = b == 0 || last});
    x = id + 3;
  }
  return layers;
}

}  // namespace

TEST_CASE("Waves: the blocks of SPAN go through three rings", "[vk_backend][waves][no_device]") {
  const std::uint32_t blocks = GENERATE(5U, 8U);
  const std::uint32_t height = GENERATE(540U, 541U, 543U, 360U, 270U, 1080U);
  const std::vector<WaveLayer> layers = span_blocks(blocks);
  int planned = 0;
  for (std::uint32_t waves = 2; waves < 16; ++waves) {
    const auto plan = plan_waves(layers, height, waves);
    if (!plan) continue;
    ++planned;
    CAPTURE(blocks, height, waves, plan->band);
    CHECK(Replay(layers, *plan).run().empty());
    CHECK(plan->band % kBandCell == 0);
    REQUIRE(plan->rings.size() == 3);
    // Two rows more per block where the outputs of the 3 × 3 take turns, three where the residual waits.
    for (const std::uint32_t rows : plan->rings) CHECK(rows <= plan->band + (3 * blocks));
  }
  CHECK(planned >= 9);
  CHECK_FALSE(plan_waves(layers, height, 1));
  CHECK_FALSE(plan_waves(layers, 24, 8));
  CHECK_FALSE(plan_waves({}, height, 4));
}

TEST_CASE("Waves: chains drawn at random read what they must", "[vk_backend][waves][no_device]") {
  std::mt19937 random(20);
  const auto draw = [&](std::uint32_t below) { return static_cast<std::uint32_t>(random() % below); };
  int planned = 0;
  int shared = 0;
  for (int round = 0; round < 3000; ++round) {
    std::vector<WaveLayer> layers(1 + draw(12));
    for (std::uint32_t i = 0; i < layers.size(); ++i) {
      layers[i].writes = i;
      layers[i].whole = draw(6) == 0;
      for (std::uint32_t r = 0; r <= draw(3); ++r) {
        const std::uint32_t back = 1 + draw(4);
        const std::uint32_t radius = draw(3);
        layers[i].reads.push_back({.tensor = back > i ? 100 + back : i - back,
                                   .radius = radius,
                                   .in_place = radius == 0 && draw(2) == 0});
      }
    }
    const std::uint32_t height = 1 + draw(300);
    const auto plan = plan_waves(layers, height, 2 + draw(6));
    if (!plan) continue;
    ++planned;
    const auto stored = std::ranges::count_if(layers, [](const WaveLayer& l) { return !l.whole; });
    shared += std::cmp_less(plan->rings.size(), stored) ? 1 : 0;
    const std::string fault = Replay(layers, *plan).run();
    CAPTURE(round, height, plan->waves, plan->band, fault);
    REQUIRE(fault.empty());
  }
  CHECK(planned > 1500);
  CHECK(shared > 1000);
}
