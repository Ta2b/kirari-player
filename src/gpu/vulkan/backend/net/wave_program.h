// The waves of a lowered program (net/waves.h): its chains of layers that each compute any rows of their
// output (net/band.h) run in turns, a band of rows through every layer before the next band, and what only
// the chain reads stays in rings of rows. The output is that of the whole program, but for the rounding of
// the tiles of rows, which start where a band does.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "gpu/vulkan/backend/net/band.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/net/waves.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// Adds a group to those of a program, in one with those that it crosses.
void add_together(std::vector<lower::Together>& groups, lower::Together group);

// Puts those chains in waves, two layers at least: their dispatches repeated wave after wave, the rings and
// the nodes that run together (Program::rings, Program::together). waves: those of the chain with the largest
// tensors, two at least; the others have fewer, by the size of theirs, and stay whole under two. bands: the
// dispatches of the program that compute any rows, in its order. False, and the program unchanged, if no
// chain has enough rows for its waves.
bool run_in_waves(const lower::Graph& graph, std::span<const BandDispatch> bands, std::uint32_t waves,
                  Program& program);

}  // namespace kirari::gpu::vk::net
