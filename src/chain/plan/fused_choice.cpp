// Les moteurs fusionnés de l'interpolation ; le contrat est dans fused_choice.h.
#include "chain/plan/fused_choice.h"

#include <utility>

#include "kernels/spec/rife.h"

namespace kirari::app::play {

// --- RIFE ---

bool rife_image_required(bool explicit_image, std::string_view backend_name) {
  return explicit_image || backend_name == "vulkan";
}

std::string rife_fused_declined(const ChainSettings& settings, bool backend_does_it, int rife_planes,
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

// --- DistilDRBA ---

std::string drba_fused_declined(const ChainSettings& settings, bool backend_does_it) {
  if (!settings.drba_fused) return "réglage éteint";
  if (settings.motion_engine != MotionEngine::DistilDrba) return "moteur du mouvement autre que DistilDRBA";
  if (!backend_does_it) return "ce moteur ne le fait pas";
  return {};
}

DrbaTier drba_tier(PrecisionTier asked, bool fused_possible, TierSupport graphs) {
  if (asked == PrecisionTier::Quality && graphs.quality)
    return {.tier = PrecisionTier::Quality, .fused = false, .why = {}};
  std::string why;
  if (asked == PrecisionTier::Quality) why = "graphe FP32 absent, Équilibre à la place";
  if (asked == PrecisionTier::Performance) why = "cran FP8 retiré, Équilibre à la place";
  return {.tier = PrecisionTier::Balanced, .fused = fused_possible, .why = std::move(why)};
}

}  // namespace kirari::app::play
