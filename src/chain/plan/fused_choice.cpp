// Les moteurs fusionnés de l'interpolation ; le contrat est dans fused_choice.h.
#include "chain/plan/fused_choice.h"

#include "kernels/spec/rife.h"

namespace kirari::app::play {

// --- RIFE ---

bool rife_image_required(bool explicit_image, std::string_view backend_name) {
  return explicit_image || backend_name == "vulkan";
}

std::string rife_fused_declined(const ChainSettings& settings, bool backend_does_it, int rife_planes) {
  if (!settings.rife_fused) return "réglage éteint";
  // GMFSS indisponible : le RIFE de repli pour toute la séance peut lui aussi être fusionné.
  if (settings.motion_engine != MotionEngine::Rife && settings.motion_engine != MotionEngine::Gmfss)
    return "moteur du mouvement autre que RIFE";
  if (!backend_does_it) return "ce moteur ne le fait pas";
  if (rife_planes != kernels::kRifeInputChannels) return "modèle à entrée v2";
  return {};
}

// --- DistilDRBA ---

std::string drba_fused_declined(const ChainSettings& settings, bool backend_does_it) {
  if (!settings.drba_fused) return "réglage éteint";
  if (settings.motion_engine != MotionEngine::DistilDrba) return "moteur du mouvement autre que DistilDRBA";
  if (!backend_does_it) return "ce moteur ne le fait pas";
  return {};
}

}  // namespace kirari::app::play
