// DistilDRBA (kernels/spec/distil_drba.h): its ONNX graph, exported by tools/drba/export_distil_drba.py and
// stored in a RIFE models folder, then its variant at the fixed size for playback's padded size
// (derived_model.h).
#pragma once

#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::string_view kDistilDrbaFile = "distil_drba_v2_lite.onnx";

struct DrbaModel {
  std::filesystem::path path;
};

// The graph from the first of these folders that has it. The flow at scale 0.5 ("_s05", once taken from 2160
// rows on) is retired: 3.8 to 4.4 dB less on a simple motion for a GPU gain never measured
// (docs/interpolation.md); an old file left in a folder is not read.
std::optional<DrbaModel> find_distil_drba(std::span<const std::filesystem::path> dirs);

// The "motion" variant of model (onnx::with_drba_motion_outputs): flow and mask instead of the image, for the
// warp after SPAN. Derived (if it is missing) in dir. Refusals: the derivation's.
std::expected<std::filesystem::path, Refusal> drba_motion_model(const std::filesystem::path& model,
                                                                const std::filesystem::path& dir);

// The graph with its "H" and "W" dimensions fixed for these padded planes, derived (if it is missing) in dir.
// Refusals: those of onnx::with_fixed_dims and derived_model.
std::expected<std::filesystem::path, Refusal> static_distil_drba(const std::filesystem::path& model,
                                                                 int padded_width, int padded_height,
                                                                 const std::filesystem::path& dir);

}  // namespace kirari::app::play
