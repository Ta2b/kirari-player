// The GridNet of GMFSS Fortuna Union's fusion read for the native kernels of the CUDA backend
// (docs/engines.md: a refusal sends the chain to Vulkan): the convolution weights and the PReLU slopes, taken
// from the ONNX that tools/gmfss/export_gmfss.py exports (initializers "gmfss.fusionnet.<module>.<i>"). The
// structure (what reads what, which sums) is that of the exported graph, held here as a table and read back
// in the graph at load time: each convolution by its node and its attributes, the decomposed PReLU before it,
// the tensor it reads and the sum it writes, the tail's PixelShuffle. Another graph is refused.
#pragma once

#include <cstddef>
#include <expected>
#include <span>

#include "core/types.h"
#include "onnx/gmfss_grid.h"

namespace kirari::onnx {

// The network: inputs x0 to x3, then 21 blocks of two convolutions and the tail (three convolutions).
// Refused: ModelUnreadable (unreadable ONNX), ModelMismatch (a weight, a node or a link is missing, or does
// not have the expected shape, with its name).
std::expected<GmfssGrid, Refusal> gmfss_grid(std::span<const std::byte> fusion);

// Does the network hold? Each convolution reads a tensor already written, with its channels (padded to 16),
// at the size its stride requires; the residual has the output's size and channels. ModelMismatch refusal.
std::expected<void, Refusal> gmfss_grid_check(const GmfssGrid& grid);

}  // namespace kirari::onnx
