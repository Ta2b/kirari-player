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

// What an engine plays of GMFSS: nothing, or its versions, NeuFlow's being under CUDA alone.
struct GmfssSupport {
  bool any = false;
  bool neuflow = false;
};
// The installed versions that it plays.
std::vector<GmfssVersion> offered_gmfss(GmfssMenuProbe& probe, std::span<const std::filesystem::path> dirs,
                                        GmfssSupport support);

std::function<void(SettingsChoices&, const PlaySettings&)> motion_models_refresh(const PlayOptions& options,
                                                                                 const PlayerPaths& paths,
                                                                                 const GpuFacts& gpu,
                                                                                 GmfssSupport support,
                                                                                 GmfssMenuProbe probe);

SettingsChoices chain_choices(Player& p, const ChainEngines& c, int auto_peak, bool source_hdr = false);

}  // namespace kirari::app::play
