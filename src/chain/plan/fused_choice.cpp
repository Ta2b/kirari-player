// The fused interpolation engines; the contract is in fused_choice.h.
#include "chain/plan/fused_choice.h"

#include "kernels/spec/rife.h"

namespace kirari::app::play {

// --- RIFE ---

std::string rife_fused_declined(const ChainSettings& settings, bool backend_does_it, int rife_planes) {
  if (!settings.rife_fused) return "setting off";
  // GMFSS unavailable: the fallback RIFE for the whole session can be fused too.
  if (settings.motion_engine != MotionEngine::Rife && settings.motion_engine != MotionEngine::Gmfss)
    return "motion engine other than RIFE";
  if (!backend_does_it) return "this engine does not do it";
  if (rife_planes != kernels::kRifeInputChannels) return "model with a v2 input";
  return {};
}

// --- DistilDRBA ---

std::string drba_fused_declined(const ChainSettings& settings, bool backend_does_it) {
  if (!settings.drba_fused) return "setting off";
  if (settings.motion_engine != MotionEngine::DistilDrba) return "motion engine other than DistilDRBA";
  if (!backend_does_it) return "this engine does not do it";
  return {};
}

}  // namespace kirari::app::play
