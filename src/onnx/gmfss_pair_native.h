// The FeatureNet and the MetricNet of GMFSS Fortuna Union's pair read for the native kernels of the CUDA
// backend (docs/engines.md: a refusal sends the chain to Vulkan): the convolution weights and the PReLU
// slopes, taken from the ONNX that tools/gmfss/export_gmfss.py exports (initializers
// gmfss.feat_ext.<block>.<i>, gmfss.metricnet.<module>). The structure is that of the wheel's code, held here
// as a table like for the GridNet (gmfss_native.h) and read back in the graph: each convolution by its nodes
// and their attributes, the decomposed PReLU in front, the tensor read and, in the MetricNet, the residual's
// sum. The FeatureNet is read only once: both images go through the same weights.
//
// The weights are read in an FP16 pair (gmfss_fortuna_union_pair.onnx): they are the same there at all the
// flow's scales.
#pragma once

#include <cstddef>
#include <expected>
#include <span>

#include "core/types.h"
#include "onnx/gmfss_pair_grid.h"

namespace kirari::onnx {

// Both networks. Refused: ModelUnreadable (unreadable ONNX), ModelMismatch (a weight, a node or a link is
// missing, or does not have the expected shape, with its name; a network that does not hold).
std::expected<GmfssPairNets, Refusal> gmfss_pair_nets(std::span<const std::byte> pair);

// Do the networks hold? Each convolution reads a tensor already written, with its channels (padded to 16), at
// the size its stride requires; the residual has the output's size and channels; the image is only read by a
// stride-2 convolution with 3 channels; all outputs are written. ModelMismatch refusal.
std::expected<void, Refusal> gmfss_pair_check(const GmfssPairNets& nets);

}  // namespace kirari::onnx
