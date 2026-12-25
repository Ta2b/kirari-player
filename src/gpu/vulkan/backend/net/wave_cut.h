// Where to cut a network into chains of layers, and in how many waves each chain goes (net/waves.h), for a
// card whose cache holds so many bytes.
//
// The memory of a card is slower than its matrix units: a layer over the whole image waits for what it reads
// and writes, and each of its dispatches after the first, which add up to its output, waits for it again. In
// waves, all this stays in the cache, as long as the rows that wait there fit in it. The more layers in a
// chain, the shorter its waves, and each of their dispatches has its start: the cut kept is the one that
// takes the least time by a model of the card (wave_cut.cpp). Vulkan says nothing of the cache: the clock
// chooses its size (tune/wave_choice.h).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "gpu/vulkan/backend/net/waves.h"

namespace kirari::gpu::vk::net {

struct WaveCard {
  std::uint64_t cache = 0;  // bytes that the waves may count on
  std::uint32_t units = 1;
};

// A layer of a run: layers that follow each other, over images of as many rows.
struct CutLayer {
  WaveLayer layer;                       // whole: read after the run, or never stored by rows
  std::size_t last_reader = 0;           // rank in the run of the last layer that reads its output
  std::uint64_t row = 0;                 // bytes of a row of its output
  std::vector<std::uint64_t> read_rows;  // and of each tensor that it reads
  std::uint32_t launches = 1;            // one after the other, each adding to the output
  std::uint32_t tiles = 0;               // of kBandCell rows, for the units to share
  double cycles = 0.0;                   // of a unit on a tile, for each launch
};

// The layers [first, last) of a run in so many waves; 1: each over the whole image.
struct WaveChain {
  std::size_t first = 0;
  std::size_t last = 0;
  std::uint32_t waves = 1;
  friend bool operator==(const WaveChain&, const WaveChain&) = default;
};

// These layers as a chain: whole, also those that another layer of the run reads further on.
std::vector<WaveLayer> chain_of(std::span<const CutLayer> run, std::size_t first, std::size_t last);

// The chains of a run, from its first layer to its last.
std::vector<WaveChain> cut_in_chains(std::span<const CutLayer> run, std::uint32_t height,
                                     const WaveCard& card);

}  // namespace kirari::gpu::vk::net
