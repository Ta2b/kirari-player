// The outputs written in the place of the residual they add. A residual block of three tensors (its input,
// the one between its two layers, its output) then takes two, and the output falls on lines that the layer
// has just read: they are in the cache of the card, where a third tensor would push out what the next layer
// reads. 64 channels at 384 × 640 are 31 MB each, and the last cache of an R9700 has 64: a layer goes from
// 124 to 96 µs there alone, and GMFSS's grid at 720p from 5.62 to 5.37 ms.
#pragma once

#include "gpu/vulkan/backend/net/program.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// Adds to the aliases of the program (Program::aliases) those of the outputs that may take that place: the
// kernel adds a pixel of the residual in the lane that writes it, once; both tensors are stored alike, in the
// arena; and nothing else reads the residual afterwards, nor at the same time.
void write_in_place(const lower::Graph& graph, Program& program);

}  // namespace kirari::gpu::vk::net
