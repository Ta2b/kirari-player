// The waves of a lowered program (net/waves.h). Its layers that compute any rows of their output (net/band.h)
// are cut into chains (net/wave_cut.h); a chain runs in turns, a band of rows through each of its layers
// before the next band, and what only the chain reads stays in rings of rows. The output is that of the whole
// program, but for the rounding of the tiles of rows, which start where a band does.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "gpu/vulkan/backend/net/band.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/net/wave_cut.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// The cut of a run of layers of so many rows: cut_in_chains for a card, or any other.
using WaveCut = std::function<std::vector<WaveChain>(std::span<const CutLayer> run, std::uint32_t height)>;

// Puts the chains of a program in waves: their dispatches repeated wave after wave, the rings, which the
// chains share, and the nodes that run together (Program::rings, Program::together). bands: the dispatches of
// the program that compute any rows, in its order. Returns how many chains run so; at 0, the program is
// unchanged.
std::size_t run_in_waves(const lower::Graph& graph, std::span<const BandDispatch> bands, const WaveCut& cut,
                         Program& program);

}  // namespace kirari::gpu::vk::net
