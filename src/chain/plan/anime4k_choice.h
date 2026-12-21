// Anime4K in the model list (Video > Upscaling): two entries next to the SPAN ONNX models, which need no file
// and no network engine. The `model` setting of play.toml names them "anime4k-fast" and "anime4k-hq"; an
// older player, which does not know them, reads them as a model outside the catalog and takes the default
// model.
// `--model=anime4k-fast` also chooses them for one playback.
//
// Anime4K upscales like SPAN (render/anime4k.h): the same working height, the same downscale, the same ×2,
// but in presentation (libplacebo) instead of the gpu thread; the chain plays without SPAN and the display
// applies the shaders to the working image. The mode (A, B or C) follows the source and the downscale.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <string_view>

#include "render/anime4k.h"

namespace kirari::app::play {

inline constexpr std::string_view kAnime4kFast = "anime4k-fast";   // M networks
inline constexpr std::string_view kAnime4kQuality = "anime4k-hq";  // VL networks
inline constexpr std::array<std::string_view, 2> kAnime4kModels{kAnime4kFast, kAnime4kQuality};

// The network size a model name designates; nullopt: an ONNX model (or empty, the default).
std::optional<render::Anime4kSize> anime4k_size(std::string_view model);
// "Anime4K Fast", "Anime4K HQ": the menu label (model_label).
std::string anime4k_label(render::Anime4kSize size);

// The choice of Anime4K for one playback: model is one of them, and upscaling runs (span_runs: otherwise the
// source is kept as is, without upscaling, as with SPAN). source_height and work_height: those of the chain
// (work_height, the height of the working image after downscaling).
std::optional<render::Anime4kChoice> anime4k_choice(std::string_view model, bool upscales, int source_height,
                                                    int work_height);

}  // namespace kirari::app::play
