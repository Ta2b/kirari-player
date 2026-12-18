// The model files of a playback: the command-line option wins, then the menu's choice (a file name next to
// the default model), then the default model; the default model's folder gives the menu's list. The catalogue
// and the levels are chain rules (model_choice.h).
#pragma once

#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "app/play/player/options.h"
#include "app/play/settings/settings.h"
#include "chain/plan/model_choice.h"
#include "core/types.h"

namespace kirari::app::play {

struct PlayerPaths;

// SPAN: --model, otherwise settings.model if it is in the catalogue, otherwise the default model; the menu
// offers the catalogue present in the folder. bundled: the models shipped with the player
// (default_model_candidates), looked up last.
std::expected<ModelChoice, Refusal> choose_model(const PlayOptions& options,
                                                 const std::filesystem::path& home,
                                                 const PlaySettings& settings,
                                                 const std::filesystem::path& bundled = {});
// RIFE: --rife-model, otherwise settings.rife_model if it is in the catalogue, otherwise the first of
// preference present. A choice missing from the folder is reported to the log and the default replaces it.
std::expected<ModelChoice, Refusal> choose_rife_model(
    const PlayOptions& options, const std::filesystem::path& home, const PlaySettings& settings,
    std::span<const std::string_view> preference = kRifeForRtx, const std::filesystem::path& bundled = {});
// Where to look for DistilDRBA's and GMFSS's graphs: the given folder (--gmfss-dir), next to the chosen RIFE
// model, in the RIFE folders, then in those of the models stored outside the package (data folder,
// ~/kirari/models/rife). GMFSS also looks in the "gmfss" neighbour of each (gmfss_places).
std::vector<std::filesystem::path> motion_model_dirs(const PlayerPaths& paths,
                                                     const std::optional<ModelChoice>& rife,
                                                     const std::optional<std::filesystem::path>& given = {});

}  // namespace kirari::app::play
