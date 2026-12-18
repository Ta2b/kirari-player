// What the settings menu knows about an opening of the chain (player_run.cpp): models, notches, engines,
// screen, refused stages.
#pragma once

#include <functional>
#include <string>

#include "app/play/engines/gmfss_model.h"
#include "app/play/live/chain_setup.h"
#include "app/play/player/player_engines.h"
#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

std::function<void(SettingsChoices&, const PlaySettings&)> motion_models_refresh(const PlayOptions& options,
                                                                                 const PlayerPaths& paths,
                                                                                 const GpuFacts& gpu,
                                                                                 bool gmfss_supported,
                                                                                 GmfssMenuProbe probe);

SettingsChoices chain_choices(Player& p, const ChainEngines& c, int auto_peak, bool source_hdr = false);

}  // namespace kirari::app::play
