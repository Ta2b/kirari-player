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
// seulement si la lecture enchaînée le lancera), et l'épisode auquel comparer celui-ci pour trouver son
// opening et son ending (Player::theme_neighbour : le suivant, sinon le précédent).
void announce_episodes(Player& p, const Chain& chain);

// La série de la vidéo sur AniList (Player::series), demandée dès qu'un réglage la veut (génériques en ligne,
// Discord, listes d'anime) et redemandée à chaque nouvelle vidéo.
void follow_series(Player& p, const Chain& chain);

// Les listes d'anime (Player::lists) : la position donnée au suivi, et les listes avancées annoncées à
// l'écran.
void follow_lists(Player& p, const Chain& chain);

// L'épisode montré sur Discord (Player::discord) quand le réglage le veut ; effacé sinon.
void follow_discord(Player& p, const Chain& chain);

// L'opening et l'ending d'une vidéo sans chapitres de générique : la recherche en fond lancée si le réglage
// le veut (Player::themes), puis son résultat posé dans les chapitres de la lecture dès qu'il arrive.
void follow_themes(Player& p, Chain& chain);

}  // namespace kirari::app::play
