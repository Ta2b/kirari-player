// Les captures d'écran pendant la lecture (lot 5) : l'image relue par l'écran après « s » est écrite en fond
// dans le dossier Images (screenshot_files.h), et un message bref dit où, ou pourquoi elle ne l'est pas.
// Interne à player_run.cpp.
#pragma once

#include "app/play/live/chain.h"
#include "app/play/player/player_engines.h"

namespace kirari::app::play {

void follow_screenshots(Player& p, Chain& chain);

}  // namespace kirari::app::play
