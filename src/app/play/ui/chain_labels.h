// Les textes de la chaîne pour l'interface : libellés des préréglages, des priorités et des niveaux, facteur
// écrit, refus de l'Auto. Le plan (src/chain/plan) n'en garde que les clés, sans traduction (ADR 0017).
#pragma once

#include <string>
#include <string_view>

#include "chain/plan/auto_config.h"
#include "chain/plan/chain_settings.h"
#include "chain/plan/factor.h"
#include "chain/plan/gpu_tier.h"

namespace kirari::app::play {

// « Auto », « Économe », « Rapide », « Normal », « Qualité », « Ultra », « Personnalisé ».
std::string_view label(Preset preset);
std::string_view label(Priority priority);  // « Fluidité », « Équilibre », « Image »
// Les noms du menu : « Economy », « Fast », « Normal », « Quality », « Ultra » (en français Économe, Rapide,
// Normal, Qualité, Ultra), ceux des valeurs. Les fichiers gardent l'entier (0 à 4), inchangé.
std::string_view tier_label(Tier tier);
// Ce que le préréglage Auto de la tranche règle, en une phrase (l'écran Prêt de l'assistant).
std::string_view tier_summary(Tier tier);
// « ×3 », « ×1,5 ».
std::string factor_text(Factor factor);
// Pourquoi l'Auto (core/free_grid.h) ne peut pas tourner : il lui faut un moteur qui calcule à un instant
// libre (pas le moteur Apple). Vide : il le peut ; sinon l'interpolation reste à ×1. Un écran de fréquence
// inconnue ne l'empêche pas : 60 Hz y sont supposés (player_run.cpp).
std::string free_refusal(MotionEngine engine);

}  // namespace kirari::app::play
