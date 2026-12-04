// L'onglet Langues et le choix des langues de l'assistant : le choix simple (sa langue, la version originale
// ou doublée) et, dans Avancé, les préférences de pistes une à une.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "app/play/session/subtitle_sync.h"
#include "app/play/settings/settings.h"

namespace kirari::app::play {

// Sa langue et la version voulue ; refait les préférences (language_presets_for) quand l'une change. En
// Custom, choisir une version revient aux préférences de cette version.
void simple_languages(std::string& own, LanguageVersion& version,
                      std::vector<media::LanguagePreset>& presets);
// Les préférences une à une, du premier choix au dernier : en changer une passe la version à Custom.
void track_choices(std::vector<media::LanguagePreset>& presets, LanguageVersion& version);

// « Caler sur l'audio » (Langues > Sous-titres) : le calage en cours ou son résultat. Fermer le menu
// l'arrête (SettingsPanel::close) : un délai ne change pas hors de la vue de celui qui l'a demandé.
struct SubtitleSyncNote {
  SubtitleSyncJob job;
  std::filesystem::path file;  // les sous-titres calés ou en calage ; d'autres choisis : la note s'efface
  std::string text;            // le résultat dit sous le bouton ; vide : rien à dire
};

// Langues : le choix simple, la taille, le délai et le calage des sous-titres, puis Avancé. video : le
// fichier lu ; subtitles : les sous-titres externes choisis (vide : aucun, ou une piste du conteneur). Vrai
// tant que le curseur du délai est tenu : le délai s'applique au relâchement (A23-12).
bool languages_page(PlaySettings& d, const std::filesystem::path& video,
                    const std::filesystem::path& subtitles, SubtitleSyncNote& sync);

}  // namespace kirari::app::play
