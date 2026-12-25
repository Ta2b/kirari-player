// The waves of a chain of layers. Layer after layer, a whole image has left the cache of the card by the time
// the next layer reads it. In waves, a band of rows goes through every layer of the chain before the next
// band does: what a layer writes is still in the cache when the next one reads it. A layer stays behind the
// one it reads by the rows it needs below its own, and the tensors that nothing reads after the chain are not
// stored whole: their rows take turns in a few rings, whose size does not depend on the length of the image.
//
// Here without the device: the rows of a layer in a wave, and the place of a row of a tensor. The kernels
// take both as push constants (net/band.h), so that no pipeline depends on the band.
// tests/unit/vk_backend/net_waves_test.cpp replays the waves on the host and checks each row read.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace kirari::gpu::vk::net {

// A layer of the chain; the tensors are named by any number.
struct WaveLayer {
  struct Read {
    std::uint32_t tensor = 0;
    std::uint32_t radius = 0;  // rows read above and below each row computed
    // The invocation that writes a row is the one that has read it, at the same place of the row: the output
    // may take the place of this tensor.
    bool in_place = false;
  };
  std::vector<Read> reads;
  std::uint32_t writes = 0;
  bool whole = false;  // its output is read after the chain, hence stored whole
};

struct WaveRows {
  std::uint32_t from = 0;
  std::uint32_t to = 0;
  bool empty() const { return from >= to; }
};

// Where the output of a layer is stored: row y at (y + shift) modulo the rows of the ring, or whole.
struct WavePlace {
  static constexpr std::uint32_t kWhole = 0xffffffffU;
  std::uint32_t ring = kWhole;
  std::int64_t shift = 0;
};

struct WavePlan {
  std::uint32_t height = 0;
  std::uint32_t band = 0;  // rows of a wave, a multiple of kBandCell
  std::uint32_t waves = 1;
  std::vector<std::uint32_t> lag;    // of each layer: rows it stays behind the first
  std::vector<WavePlace> places;     // of the output of each layer
  std::vector<std::uint32_t> rings;  // rows of each

  WaveRows rows(std::uint32_t wave, std::size_t layer) const;
};

// Rows that a tile of the kernels computes together: a wave of any other height would leave some of them
// idle.
inline constexpr std::uint32_t kBandCell = 4;

// The chain in this many waves, two at least; nothing if the image has too few rows for them.
std::optional<WavePlan> plan_waves(std::span<const WaveLayer> layers, std::uint32_t height,
                                   std::uint32_t waves);

}  // namespace kirari::gpu::vk::net
