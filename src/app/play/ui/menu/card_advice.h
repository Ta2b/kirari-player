// Les recommandations des infobulles selon la carte : la tranche de la machine (gpu_tier.h), classée par
// puissance pour kirari (docs/engines.md). Une 4070 Ti et une 1080 Ti ne reçoivent pas le même
// conseil.
#pragma once

#include <string>
#include <string_view>

#include "chain/plan/gpu_tier.h"

namespace kirari::app::play {

struct SettingsChoices;

struct CardAdvice {
  Tier tier = Tier::Normal;
  bool tensor_cores = false;   // une NVIDIA RTX : GMFSS et CUDA
  int display_height = 0;      // 0 : écran inconnu
  bool slow_networks = false;  // sans unités matricielles : l'Auto prend ArtCNN C4F16 (SettingsChoices)
};
CardAdvice card_advice(const SettingsChoices& choices);

// « Recommandé : {valeur} (niveau Rapide de cette carte). », la fin d'une infobulle (split_tip).
std::string recommended_for(const CardAdvice& card, std::string_view value);

// Les valeurs conseillées, comme le préréglage Auto de la tranche les règle (auto_config.cpp).
std::string model_advice(const CardAdvice& card);        // le modèle de la tranche
std::string work_height_advice(const CardAdvice& card);  // celle de l'Auto sur cet écran, ou la source
std::string interpolation_level_advice(const CardAdvice& card);

// La phrase de recommandation d'une valeur conseillée pour la carte de choices.
std::string advice_line(const SettingsChoices& choices, std::string (*value)(const CardAdvice&));

}  // namespace kirari::app::play
