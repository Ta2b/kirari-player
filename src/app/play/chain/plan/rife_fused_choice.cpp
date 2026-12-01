// Le choix de RIFE fusionné ; le contrat est dans rife_fused_choice.h.
#include "app/play/chain/plan/rife_fused_choice.h"

#include "kernels/spec/rife.h"

namespace kirari::app::play {

bool rife_image_required(bool explicit_image, std::string_view backend_name) {
  return explicit_image || backend_name == "vulkan";
}

std::string rife_fused_declined(const PlaySettings& settings, bool backend_does_it, int rife_planes,
                                PrecisionTier tier) {
  if (!settings.rife_fused) return "réglage éteint";
  // GMFSS indisponible : le RIFE de repli pour toute la séance peut lui aussi être fusionné.
  if (settings.motion_engine != MotionEngine::Rife && settings.motion_engine != MotionEngine::Gmfss)
    return "moteur du mouvement autre que RIFE";
  if (!backend_does_it) return "ce moteur ne le fait pas";
  if (tier != PrecisionTier::Balanced) return "cran de précision hors Équilibre";
  if (rife_planes != kernels::kRifeInputChannels) return "modèle à entrée v2";
  return {};
}

}  // namespace kirari::app::play
