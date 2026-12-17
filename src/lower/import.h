// Import of an ONNX model into the IR: tensors, sorted nodes, typed attributes.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <span>

#include "core/types.h"
#include "lower/ir.h"
#include "lower/onnx_model.h"

namespace kirari::lower {

// Opsets of the default ONNX domain whose semantics the import knows.
inline constexpr std::int64_t kMinOpset = 11;
inline constexpr std::int64_t kMaxOpset = 23;

// Constant nodes become constant tensors; an operator outside the IR's set is refused (OperatorUnknown) with
// its name.
std::expected<Graph, Refusal> import_model(const onnx::Model& model);

// read_onnx() then import_model().
std::expected<Graph, Refusal> load_onnx(std::span<const std::byte> bytes);
std::expected<Graph, Refusal> load_onnx_file(const std::filesystem::path& path);

}  // namespace kirari::lower
