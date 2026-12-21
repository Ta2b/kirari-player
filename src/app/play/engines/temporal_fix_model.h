// The temporal stabilization models (temporal_fix.h): the ONNX files of pifroggi/vs_temporalfix (Apache 2.0),
// shipped in models/temporalfix, then their playback variant (derived_model.h): the input of the seven
// stacked images (1 × 21 × H × W) split into seven 1 × 3 × H × W inputs (onnx/onnx_frames.h), which the gpu
// stage runs without a copy, and, by default, the network at half size. H and W stay free: fixed, the
// network's grids became 6.5 GB of constants in the former TensorRT engine (docs/temporalfix.md).
#pragma once

#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>

#include "chain/plan/temporal_fix.h"
#include "core/types.h"
#include "onnx/onnx_cache.h"

namespace kirari::app::play {

// The folder where the shipped models are stored under the player's models (their input: kTemporalFixInput,
// temporal_fix.h).
inline constexpr std::string_view kTemporalFixDir = "temporalfix";

// The model for this strength in the first of these folders that has it; nothing when off, or missing
// everywhere.
std::optional<std::filesystem::path> find_temporal_fix(TemporalFix fix,
                                                       std::span<const std::filesystem::path> dirs);

// The encoder's split (onnx/onnx_cache.h): each image is only encoded once, its features kept next to it in
// the window (temporal_window.h).
onnx::EncoderCache temporal_fix_cache(bool half);

// The window to build: input split into kTemporalFixFrames images, followed by their kTemporalFixFrames kept
// features, at half size if half, in dir. One file per model and per variant, whatever the work size.
// Refusals: those of derived_model and the splits.
std::expected<std::filesystem::path, Refusal> temporal_fix_graph(const std::filesystem::path& model,
                                                                 bool half, const std::filesystem::path& dir);
// The encoder to build: an image 1 × 3 × H × W → its features (onnx::feature_channels channels).
std::expected<std::filesystem::path, Refusal> temporal_fix_encoder(const std::filesystem::path& model,
                                                                   bool half,
                                                                   const std::filesystem::path& dir);

// The work size the stabilization takes: even, and a multiple of 4 at half size (the network then reads an
// even image). False: playback goes without it.
constexpr bool temporal_fix_fits(int width, int height, bool half) {
  const int step = half ? 4 : 2;
  return width > 0 && height > 0 && width % step == 0 && height % step == 0;
}

}  // namespace kirari::app::play
