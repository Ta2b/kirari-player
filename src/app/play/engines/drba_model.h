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
// The same network with the flow estimated at scale 0.5 (export_distil_drba.py --scale 0.5), advised by
// DistilDRBA's author at 4K: planes padded to a multiple of 128.
inline constexpr std::string_view kDistilDrbaHalfFile = "distil_drba_v2_lite_s05.onnx";
inline constexpr int kDistilDrbaHalfAlign = 128;

struct DrbaModel {
  std::filesystem::path path;
  int align = 64;  // multiple of the padded planes: 128 for the flow at scale 0.5
  // The preferred graph was missing: it is the other one. To be said in the log, the fallback works both
  // ways.
  bool fallback = false;
};

// The graph from the first of these folders that has it: the one with the flow at scale 0.5 first if
// prefer_half, the other first otherwise; each serves as the other's fallback.
std::optional<DrbaModel> find_distil_drba(std::span<const std::filesystem::path> dirs,
                                          bool prefer_half = false);

// The flow at scale 0.5 for this estimation height: from 2160 rows on, the advice of DistilDRBA's author.
// Measured on the quality bench: the half flow does four times fewer operations and 34 to 41 % less time on
// the processor, for 3.8 to 4.4 dB less on a simple motion and as much as the whole flow on an action
// excerpt. At 1440 rows the whole flow stays light: the loss is not justified there. The GPU gain is not
// measured: the player says so on screen when the half flow loads (player_engines.cpp).
inline constexpr int kDrbaHalfFlowHeight = 2160;
bool drba_half_flow(int work_height);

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
