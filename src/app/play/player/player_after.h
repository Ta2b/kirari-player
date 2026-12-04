// Après la boucle d'une ouverture de la chaîne (player_run.cpp) : ce qui la fait rouvrir sans que
// l'utilisateur l'ait demandé. Interne à player_run.cpp.
#pragma once

#include <optional>
#include <string>

#include "app/play/live/chain.h"
#include "app/play/player/player_engines.h"
#include "app/play/session/episodes.h"
#include "app/play/session/session.h"
#include "core/types.h"

namespace kirari::app::play {

// La source a changé de taille (au-delà de 4 fois par minute : un refus, rangé dans `failure`), le
// fichier grandit encore, ou la vidéo est finie et l'épisode suivant du dossier est demandé : marque
// chain.reopen (et chain.next_file). Rien quand la chaîne se rouvre déjà ou quand la lecture a échoué.
void plan_follow_up(Player& p, Chain& chain, const Session& session, const GrowingFile& opened_file,
                    std::optional<Refusal>& failure);

// Les épisodes voisins du dossier, donnés à la barre : les boutons ⏮ et ⏭, et l'annonce de fin (le suivant,
// seulement si la lecture enchaînée le lancera).
void announce_episodes(Player& p, const PlaySettings& running);

}  // namespace kirari::app::play
