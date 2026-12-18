// What the player reads from a RIFE model before preparing it: its input planes, and the height below which
// half-size motion does not serve.
#pragma once

#include <expected>
#include <filesystem>

#include "core/types.h"

namespace kirari::app::play {

// The height from which a motion estimated at half size serves (RIFE's per-pair scale): below it, it would be
// estimated under 360p, where the flow gets lost (artifacts on text, observed).
inline constexpr int kHalfMotionMinHeight = 720;

// The RIFE model's input planes: 11 (vs-mlrt v1 exports) or 7 (v2, grid in the graph). Refusals:
// ModelUnreadable, InputMismatch for another number of planes.
std::expected<int, Refusal> rife_input_planes(const std::filesystem::path& rife_onnx);

}  // namespace kirari::app::play
