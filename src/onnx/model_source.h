// The whole ONNX file, as the splits and the backends read it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <vector>

#include "core/types.h"

namespace kirari::onnx {

// Largest ONNX read: 2 GiB, the limit of a protobuf message. Beyond that, the weights are necessarily
// external.
inline constexpr std::uintmax_t kMaxOnnxBytes = std::uintmax_t{2} << 30U;

// The whole ONNX file, in a single read (from 1 byte to kMaxOnnxBytes): ModelUnreadable otherwise.
std::expected<std::vector<std::byte>, Refusal> read_onnx_bytes(const std::filesystem::path& file);

}  // namespace kirari::onnx
