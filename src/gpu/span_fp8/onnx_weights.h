// The SPAN weights read from its ONNX, stored as the ".span8" package wants them, with the ONNX reader of the
// lower module. Without a GPU; the activation scales stay at 1.
#pragma once

#include <expected>
#include <filesystem>
#include <span>

#include "core/types.h"
#include "gpu/span_fp8/package.h"
#include "lower/onnx_model.h"

namespace kirari::gpu::span_fp8 {

// The graph of an AnimeJaNai "unshuffle" SPAN: names and shapes of the weights, the 1 + 3·blocks convolution
// tensors the kernels read in FP16, the model's 2×2 unshuffle and DepthToSpace(4). The b8f64 (8 blocks of 64
// channels) and the b5f48 (5 blocks of 48 real channels, stored in 64) are taken; any other graph is refused
// (FormatUnsupported), with the reason. The scales of the returned package are 1, which the FP16 kernels
// ignore (a field left from the FP8 package format).
std::expected<Package, Refusal> package_from_onnx(const lower::onnx::Model& model);

// read_onnx then package_from_onnx. Refusal FileUnreadable if the file cannot be read.
std::expected<Package, Refusal> package_from_onnx_file(const std::filesystem::path& path);

}  // namespace kirari::gpu::span_fp8
