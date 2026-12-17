// The fused interpolation engines (kernels/spec/rife_fused.h, drba_fused.h): should they be tried for this
// playback? They are when the setting wants it, the engine can do it and their network is the motion engine.
// What remains, recognizing the model and building the engines, is judged by trying them (chain_setup.cpp,
// player_engines.cpp): a refusal keeps the whole network.
#pragma once

#include <string>

#include "chain/plan/chain_settings.h"

namespace kirari::app::play {

// --- RIFE ---

// Empty: fused RIFE is tried. Otherwise the reason, for the log. RIFE is too when its input is v1's (11
// planes).
std::string rife_fused_declined(const ChainSettings& settings, bool backend_does_it, int rife_planes);

// --- DistilDRBA ---

// Empty: fused DistilDRBA is tried. Otherwise the reason, for the log.
std::string drba_fused_declined(const ChainSettings& settings, bool backend_does_it);

}  // namespace kirari::app::play
