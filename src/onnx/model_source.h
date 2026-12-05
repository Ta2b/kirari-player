// Le fichier ONNX entier, tel que les découpes et les backends le lisent.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <vector>

#include "core/types.h"

namespace kirari::onnx {

// Plus grand ONNX lu : 2 Gio, la limite d'un message protobuf. Au-delà, les
// poids sont forcément externes.
inline constexpr std::uintmax_t kMaxOnnxBytes = std::uintmax_t{2} << 30U;

// Le fichier ONNX entier, d'un seul read (de 1 octet à kMaxOnnxBytes) : ModelUnreadable sinon.
std::expected<std::vector<std::byte>, Refusal> read_onnx_bytes(const std::filesystem::path& file);

}  // namespace kirari::onnx
