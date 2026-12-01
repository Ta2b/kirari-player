// Les réglages et les options de la ligne de commande, l'un dans l'autre : une option remplace le réglage
// pour la lecture, sans l'écrire dans play.toml. À part de settings.h, pour que le plan de la chaîne lise les
// réglages sans voir la ligne de commande.
#pragma once

#include "app/play/player/options.h"
#include "app/play/settings/settings.h"

namespace kirari::app::play {

// Les réglages de cette lecture : ceux de play.toml, remplacés par les options données.
PlaySettings settings_for(const PlaySettings& saved, const PlayOptions& options);
// Ce que play.toml doit garder : les réglages en cours, sauf ceux qu'une option a donnés pour cette
// lecture et que le menu n'a pas changés depuis (started : ceux du début de la lecture) ; ceux-là
// gardent la valeur du fichier. Une option d'essai n'y entre jamais.
PlaySettings settings_to_save(const PlaySettings& running, const PlaySettings& from_file,
                              const PlaySettings& started, const PlayOptions& options);
// Les options de lecture qui en découlent (modèle, hauteur, RIFE, HDR).
PlayOptions options_for(const PlayOptions& options, const PlaySettings& settings);

}  // namespace kirari::app::play
