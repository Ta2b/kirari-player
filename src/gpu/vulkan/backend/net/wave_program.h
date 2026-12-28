// The waves of a lowered program (net/waves.h): its longest chain of layers that each compute any rows of
// their output (net/band.h) runs in turns, a band of rows through every layer before the next band, and what
// only the chain reads stays in rings of rows. The output is that of the whole program, but for the rounding
// of the tiles of rows, which start where a band does.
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

// The plan of a program in this many waves, two at least; nothing without a chain of two layers, or if their
// image has too few rows. bands: the dispatches of the program that compute any rows, in its order.
std::optional<WavePlan> wave_plan(const lower::Graph& graph, const Program& program,
                                  std::span<const BandDispatch> bands, std::uint32_t waves);

// Adds a group to those of a program, in one with those that it crosses.
void add_together(std::vector<lower::Together>& groups, lower::Together group);

// Puts that chain in waves: its dispatches repeated wave after wave, the rings and the nodes that run
// together (Program::rings, Program::together). False, and the program unchanged, where there is no plan.
bool run_in_waves(const lower::Graph& graph, std::span<const BandDispatch> bands, std::uint32_t waves,
                  Program& program);

}  // namespace kirari::gpu::vk::net
