// L'opening et l'ending d'un épisode demandés à AniSkip (api.aniskip.com/v2, base communautaire de
// plages à passer), en option et éteint par défaut : l'identifiant MyAnimeList de la série (anilist.h), le
// numéro de l'épisode (episode_name.h) et sa durée partent vers AniSkip, rien d'autre.
//
// Les plages d'AniSkip valent pour une version de l'épisode : mesuré le 4 décembre 2026 sur Frieren 1, trois
// durées demandées (1420, 1510, 1560 s) rendent trois openings différents (34, 117 et 3 s). Une plage n'est
// gardée que si sa durée d'épisode est à kAniSkipLengthSlackS de la nôtre.
#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>

#include "app/play/session/chapters.h"
#include "core/types.h"

namespace kirari::app::play {

inline constexpr double kAniSkipLengthSlackS = 3.0;

// --- Questions et réponses (sans réseau) ---

std::string aniskip_url(int mal_id, int episode, double length_s);
// Les plages de la réponse d'AniSkip pour un épisode de length_s secondes : « op » (sinon « mixed-op »)
// pour l'opening, « ed » (sinon « mixed-ed ») pour l'ending ; une plage d'une autre version est écartée.
EpisodeThemes aniskip_themes(std::string_view answer, double length_s);

// --- Réseau ---

// La question (quelques secondes au plus). Un épisode inconnu rend des génériques vides ; un refus dit
// pourquoi on n'a pas pu demander (pas de connexion, pas de curl…).
std::expected<EpisodeThemes, Refusal> ask_aniskip(int mal_id, int episode, std::int64_t duration_us,
                                                  const std::stop_token& stop);

}  // namespace kirari::app::play
