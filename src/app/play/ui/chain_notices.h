// Ce que l'écran dit d'une chaîne ouverte : un moteur fusionné refusé, une précision réduite pour la vitesse.
// Les faits viennent du plan (chain_shape.h) et du backend ; ici seulement leur phrase.
#pragma once

#include <string>

#include "app/play/chain/plan/chain_shape.h"
#include "app/play/i18n/i18n.h"
#include "gpu/backend.h"

namespace kirari::app::play {

// L'avis de l'ouverture quand un moteur fusionné a été refusé ; vide sinon.
i18n::Translated fused_refusal_notice(const OpenedChain& opened);

// L'avis d'une perte de précision consentie à la vitesse (repli Vulkan, C45-01) : le nombre de couches, la
// perte contre le calcul en float et le gain de vitesse, chacun dit « non mesuré » quand il l'est. Vide sans
// couche.
i18n::Translated reduced_precision_notice(const std::string& engine, const gpu::PrecisionNotice& reduced);

}  // namespace kirari::app::play
