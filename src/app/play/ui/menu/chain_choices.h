// What the settings menu knows about an opening of the chain (player_run.cpp): models, notches, engines,
// screen, refused stages.
#pragma once

#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "app/play/engines/gmfss_model.h"
#include "app/play/live/chain_setup.h"
#include "app/play/player/player_engines.h"
#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

// The installed versions of GMFSS, for an engine that plays it (BackendCaps::gmfss).
std::vector<GmfssVersion> offered_gmfss(GmfssMenuProbe& probe, std::span<const std::filesystem::path> dirs,
                                        bool plays);

std::function<void(SettingsChoices&, const PlaySettings&)> motion_models_refresh(const PlayOptions& options,
                                                                                 const PlayerPaths& paths,
                                                                                 const GpuFacts& gpu,
                                                                                 bool plays_gmfss,
                                                                                 GmfssMenuProbe probe);

SettingsChoices chain_choices(Player& p, const ChainEngines& c, int auto_peak, bool source_hdr = false);

}  // namespace kirari::app::play
