// The ONNX files of a playback: the SPAN model and the RIFE model. The command-line option wins, then the
// menu's choice (a file name next to the default model), then the default model; the default model's
// directory gives the menu's list.
#pragma once

#include <array>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "chain/plan/chain_settings.h"
#include "chain/plan/gpu_facts.h"
#include "chain/plan/precision.h"
#include "chain/plan/work_size.h"
#include "core/types.h"

namespace kirari::app::play {

struct ModelChoice {
  std::filesystem::path path;
  std::vector<std::string> available;  // files of the directory offered in the menu, sorted
  std::string default_name;            // the one an empty name designates
};

// The SPAN models the menu offers (no "legacy" model from the AnimeJaNai directory, like Compact SD 1.x):
// AnimeJaNai HD V3.1, Performance or Balanced, with or without Sharp1, and ArtCNN, much lighter, for small
// cards: C4F32 (32 channels) and C4F16 (16 channels, about four times less computation, for the weakest
// iGPUs). --model reads any other file, for trials; a play.toml setting that names another model falls back
// to the default.
inline constexpr std::string_view kLightSpanModel = "2x_ArtCNN_C4F32_rgb_fp16.onnx";
inline constexpr std::string_view kLightestSpanModel = "2x_ArtCNN_C4F16_rgb_fp16.onnx";
inline constexpr std::array<std::string_view, 6> kSpanCatalogue{
    "2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
    "2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx",
    "2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
    "2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx",
    kLightSpanModel,
    kLightestSpanModel};
// The player's default SPAN (an empty `model` setting): Sharp1 Performance, b5f48.
inline constexpr std::string_view kDefaultSpanModel = kSpanCatalogue[3];

// Catalog models with 2×2 unshuffling need two even dimensions. An odd logical shape is refused until the
// dedicated padding is qualified.
constexpr bool span_unshuffle_fits(std::string_view filename, WorkSize work) {
  return !filename.contains("_unshuffle") || even_dimensions(work.width, work.height);
}

// The RIFE versions of the menu (kInterpLevels): RIFE 4.25 (the most precise: 7.1 ms per pass at 720p on a
// 4070 Ti) and RIFE 4.22 lite (the lightest in parameters, with thin lines; in time barely cheaper natively
// on a 4070 Ti, 3.37 ms per pass against 3.6 to 4.0). An old play.toml that names a retired model falls on
// the closest one (interp_retired.h). The vs-mlrt ONNX exports with 11 input planes, in FP16, as converted by
// animejanai-inference (tools/release/fetch-models.sh). In animejanai, the grid is in FP32 and part of the
// Resize ops read FP16. Measured loss: 0.9 dB against the true frame at 720p, 1.2 dB at 1024 lines, against
// the same graph entirely in FP32; those Resize ops moved to FP32 recover nothing (47.56 dB on both sides),
// the loss is elsewhere. --rife-model reads any other file, for trials.
//
// The default model, the first present in this order: 4.25 on a card with matrix units (gpu_facts.h:
// matrix_units: an RTX, an AMD card with WMMA, RDNA 3 and 4, an Intel card with XMX, Arc A and B, Lunar
// Lake), 4.22 lite if it is missing; 4.22 lite, lighter, on other cards (AMD without WMMA, Intel without XMX,
// GTX), 4.25 if it is missing. No historical model is taken automatically if both public models are missing.
inline constexpr std::array<std::string_view, 2> kRifeForRtx{kRife425File, kRife422LiteFile};
inline constexpr std::array<std::string_view, 2> kRifeForOthers{kRife422LiteFile, kRife425File};
std::span<const std::string_view> rife_preference(const GpuFacts& gpu);

}  // namespace kirari::app::play
