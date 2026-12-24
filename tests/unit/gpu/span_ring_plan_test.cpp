// The waves and the rings of the resident Winograd of SPAN (nets/span/band_plan.h), without CUDA: the
// launches of ResidentBody (nets/span/resident.cu) replayed row by row. Each row read must come from the
// expected layer, at this frame, in a ring where others take its place; every row must be written once; no
// cell may see a row thrown away since. Then the rule that cuts the waves for a card.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "gpu/nvidia/nets/span/band_plan.h"

namespace kirari::gpu::cuda::span_bands {
namespace {

class Rig {
 public:
  Rig(int height, int band, int blocks) : height_(height), band_(band), blocks_(blocks) {
    for (std::size_t i = 0; i < places_.size(); ++i) {
      const auto tensor = static_cast<Tensor>(i);
      const int rows = tensor == Tensor::S ? height : std::min(ring_rows(tensor, band, blocks), height);
      places_[i].assign(static_cast<std::size_t>(rows), Row{});
    }
  }

  void frame(int number) {
    frame_ = number;
    written_.assign(static_cast<std::size_t>(3 * blocks_ + 2), 0);
    for (int i = 0; i < waves(band_, height_, blocks_); ++i)
      launches(wave(i * band_, band_, height_, blocks_));
    for (const int rows : written_)
      if (rows != height_) fail("a layer wrote " + std::to_string(rows) + " rows");
  }
  const std::string& first_failure() const { return failure_; }

 private:
  static constexpr int kUndefined = -2;  // thrown away, not written since
  struct Row {
    int layer = -1, y = -1, frame = 0;
  };

  void launches(const Wave& front) {
    write(Tensor::X, 0, front.rows(0), 0);
    for (int b = 0; b < blocks_; ++b)
      for (int i = 0; i < 3; ++i) {
        const int layer = 3 * b + i + 1;
        const Rows rows = front.rows(layer);
        const Link to = link(b, i);
        if (rows.from >= rows.to) continue;
        drop(dropped(front, b, i, blocks_));
        read(to.from, b, {rows.from - 1, rows.to + 1}, layer - 1);
        see(to.from, b, rows, layer);
        if (i == 2) read(link(b, 0).from, b, rows, 3 * b);  // the gate's x
        write(to.to, b, rows, layer);
      }
    const int last = 3 * blocks_;
    const Rows rows = front.rows(last);
    if (rows.from >= rows.to) return;
    read(Tensor::S, blocks_ - 1, rows, 3);
    read(Tensor::X, blocks_ - 1, rows, last);
    read(Tensor::T1, blocks_ - 1, rows, last - 2);
    write(Tensor::S, 0, rows, last + 1);
  }

  // The place of row y in its ring.
  Row& at(Tensor tensor, int block, int y) {
    auto& rows = places_[static_cast<std::size_t>(tensor)];
    return rows[static_cast<std::size_t>((y + ring_shift(tensor, block)) % static_cast<int>(rows.size()))];
  }
  void read(Tensor tensor, int block, Rows want, int layer) {
    for (int y = std::max(0, want.from); y < std::min(height_, want.to); ++y) {
      const Row& have = at(tensor, block, y);
      if (have.layer != layer || have.y != y || have.frame != frame_)
        fail("row " + std::to_string(y) + " of layer " + std::to_string(layer) + ": found row " +
             std::to_string(have.y) + " of layer " + std::to_string(have.layer));
    }
  }
  void drop(const Dropped& of) {
    for (int y = of.rows.from; y < of.rows.to; ++y) at(of.tensor, of.block, y).layer = kUndefined;
  }
  // The rows of the image that the cells of these rows read, whatever they hold.
  void see(Tensor tensor, int block, Rows rows, int layer) {
    const int top = rows.from - (rows.from + layer) % kCell, cells = (rows.to - top + kCell - 1) / kCell;
    for (int y = std::max(0, top - 1); y < std::min(height_, top + cells * kCell + 1); ++y)
      if (at(tensor, block, y).layer == kUndefined)
        fail("a cell of layer " + std::to_string(layer) + " sees row " + std::to_string(y) + ", thrown away");
  }
  void write(Tensor tensor, int block, Rows rows, int layer) {
    for (int y = rows.from; y < rows.to; ++y)
      at(tensor, block, y) = {.layer = layer, .y = y, .frame = frame_};
    written_[static_cast<std::size_t>(layer)] += std::max(0, rows.to - rows.from);
  }
  void fail(std::string what) {
    if (failure_.empty()) failure_ = std::move(what);
  }

  int height_, band_, blocks_, frame_ = 0;
  std::array<std::vector<Row>, 1 + kRings> places_;
  std::vector<int> written_;
  std::string failure_;
};

}  // namespace

TEST_CASE("SPAN rings: each row read comes from the expected layer", "[gpu][span]") {
  const int height = GENERATE(48, 50, 135, 240, 270, 360, 540, 720);
  const int blocks = GENERATE(2, 3, 5, 8);
  for (int band = std::max(8, blocks + 2 + (4 - (blocks + 2) % 4) % 4); band <= height + 3; band += 4) {
    Rig rig(height, band, blocks);
    rig.frame(1);
    rig.frame(2);
    INFO(height << " rows, waves of " << band << ", " << blocks << " blocks: " << rig.first_failure());
    CHECK(rig.first_failure().empty());
  }
}

TEST_CASE("SPAN rings: a launch reaches less than twice the rows of a ring", "[gpu][span]") {
  // Ring::at only takes one turn off: from the row above the first one to the row under the last one.
  for (const int blocks : {2, 3, 5, 8})
    for (const int band : {12, 32, 64, 92})
      for (int i = 0; i < waves(band, 540, blocks); ++i)
        for (int layer = 1; layer <= 3 * blocks; ++layer) {
          const Rows rows = wave(i * band, band, 540, blocks).rows(layer);
          if (rows.from >= rows.to) continue;
          for (const Tensor tensor : {Tensor::X, Tensor::T1, Tensor::T2})
            CHECK(std::min(rows.to + 1, 540) - std::max(rows.from - 1, 0) <=
                  ring_rows(tensor, band, blocks) + 1);
        }
}

TEST_CASE("SPAN rings: the default waves for each card", "[gpu][span]") {
  constexpr std::int64_t kMiB = std::int64_t{1} << 20;
  struct Card {
    std::int64_t mib;
    int sms;
  };
  const auto band = [](Card card, int height, int channels) {
    const int width = height * 16 / 9;  // of half resolution, like height
    return ring_band({.cache = card.mib * kMiB,
                      .sms = card.sms,
                      .row = std::int64_t{width} * channels * 2,
                      .height = height,
                      .columns = (width + 31) / 32,
                      .blocks = channels == 64 ? 8 : 5});
  };
  constexpr Card kRtx3080{5, 68}, kRtx4060{24, 24}, kRtx4070Ti{48, 60}, kRtx4090{72, 128};
  CHECK(band(kRtx3080, 540, 64) == 0);  // no wave fits
  CHECK(band(kRtx3080, 360, 48) == 0);  // eight rows would, less than a tile per SM
  CHECK(band(kRtx4060, 540, 64) == 32);
  CHECK(band(kRtx4070Ti, 540, 64) == 80);
  CHECK(band(kRtx4070Ti, 540, 48) == 112);
  CHECK(band(kRtx4070Ti, 240, 48) == 0);  // the image fits
  CHECK(band(kRtx4090, 540, 64) == 136);

  for (const int height : {120, 240, 360, 540, 720})
    for (const int channels : {48, 64})
      for (const Card card :
           {kRtx3080, kRtx4060, kRtx4070Ti, kRtx4090, Card{12, 20}, Card{32, 36}, Card{96, 170}}) {
        const int rows = band(card, height, channels), blocks = channels == 64 ? 8 : 5;
        INFO(card.mib << " MiB, " << height << " rows, " << channels << " channels: waves of " << rows);
        CHECK(rows % 4 == 0);
        CHECK(rows < height);
        if (rows == 0) continue;
        CHECK(rows >= blocks + 2);  // a row at least for the last wave
        const std::int64_t row = std::int64_t{height * 16 / 9} * channels * 2;
        CHECK((4 * rows + 7 * blocks) * row <= card.mib * kMiB);
      }
}

}  // namespace kirari::gpu::cuda::span_bands
