// French table of the playback bar, the tracks and the notifications (i18n_fr.h), and french_entries(), which
// gathers all the tables. Each entry: (English key, French).
#include "app/play/i18n/i18n_fr.h"

#include <array>
#include <vector>

namespace kirari::app::play::i18n {
namespace {

constexpr std::array kPlayer{
    Entry{" · forced", " · forcés"},
    Entry{" — without the anime grade ({})", " — sans l'étalonnage anime ({})"},
    Entry{" — warning: audio and subtitles stop early, the source could not be read again ({})",
          " — attention : l'audio et les sous-titres s'arrêtent avant la fin, la source n'a pas pu être "
          "relue ({})"},
    Entry{"Arabic", "Arabe"},
    Entry{"Audio", "Audio"},
    Entry{"Audio track (a)", "Piste audio (a)"},
    Entry{"Audio track refused", "Piste audio refusée"},
    Entry{"Audio: {}", "Audio : {}"},
    Entry{"Chapter {}/{}", "Chapitre {}/{}"},
    Entry{"Chinese", "Chinois"},
    Entry{"Credits skipped", "Générique passé"},
    Entry{"Opening", "Opening"},
    Entry{"Ending", "Ending"},
    Entry{"Opening skipped", "Opening passé"},
    Entry{"Ending skipped", "Ending passé"},
    Entry{"Skip credits", "Passer le générique"},
    Entry{"Skip opening", "Passer l'opening"},
    Entry{"Skip ending", "Passer l'ending"},
    Entry{"Next episode", "Épisode suivant"},
    Entry{"Screenshot saved in {}", "Capture enregistrée dans {}"},
    Entry{"Screenshot failed (see the log)", "Capture impossible (voir le journal)"},
    Entry{"Screenshot skipped: the previous ones are still being saved",
          "Capture laissée : les précédentes s'enregistrent encore"},
    Entry{"Screenshot skipped: no free name left for this instant",
          "Capture laissée : plus aucun nom libre pour cet instant"},
    Entry{"Starts in {}", "Commence dans {}"},
    Entry{"Play now", "Lire maintenant"},
    Entry{"Watch credits", "Voir le générique"},
    Entry{"Update my lists with this series?", "Mettre à jour mes listes avec cette série ?"},
    Entry{"Yes", "Oui"},
    Entry{"Other season", "Autre saison"},
    Entry{"Not this folder", "Pas ce dossier"},
    Entry{"1 episode", "1 épisode"},
    Entry{"{} episodes", "{} épisodes"},
    Entry{"{}: episode {} marked as watched", "{} : épisode {} marqué comme vu"},
    Entry{"{}: series completed", "{} : série terminée"},
    Entry{"{}: the key was refused, connect again in the settings",
          "{} : clé refusée, reconnectez-vous dans les paramètres"},
    Entry{"Next episode (N): {}", "Épisode suivant (N) : {}"},
    Entry{"Start of the episode, then the previous one (Shift+N)",
          "Début de l'épisode, puis le précédent (Maj+N)"},
    Entry{"Start of the episode", "Début de l'épisode"},
    Entry{"End of the episode", "Fin de l'épisode"},
    Entry{"Show the remaining time", "Afficher le temps restant"},
    Entry{"Show the total duration", "Afficher la durée totale"},
    Entry{"DistilDRBA unavailable", "DistilDRBA indisponible"},
    Entry{"DistilDRBA unavailable: using RIFE", "DistilDRBA indisponible : RIFE à la place"},
    Entry{"Downscale: {}", "Réduction : {}"},
    Entry{"Dutch", "Néerlandais"},
    Entry{"Our CUDA kernels gave a wrong image on this card: Vulkan takes over (see log)",
          "Nos noyaux CUDA donnent une image fausse sur cette carte : Vulkan prend le relais (voir le "
          "journal)"},
    Entry{"Checking the CUDA kernels", "Vérification des noyaux CUDA"},
    Entry{"Our CUDA kernels crashed on this card: the player restarted under Vulkan",
          "Nos noyaux CUDA ont planté sur cette carte : le lecteur a redémarré sous Vulkan"},
    Entry{"Our CUDA kernels are set aside for this chain on this card (see log): Vulkan plays it.",
          "Nos noyaux CUDA sont mis de côté pour cette chaîne sur cette carte (voir le journal) : Vulkan la "
          "joue."},
    Entry{"Our CUDA kernels were refused on this card and Vulkan cannot take over (see log)",
          "Nos noyaux CUDA sont refusés sur cette carte et Vulkan ne peut pas prendre le relais (voir le "
          "journal)"},
    Entry{"The display was turned off or disconnected: the player restarted",
          "L'écran a été éteint ou débranché : le lecteur a redémarré"},
    Entry{"Our CUDA kernels did not run on this card: Vulkan takes over (see log)",
          "Nos noyaux CUDA ne tournent pas sur cette carte : Vulkan prend le relais (voir le journal)"},
    Entry{"The CUDA kernels could not be checked against Vulkan on this card (see log)",
          "Les noyaux CUDA n'ont pas pu être vérifiés contre Vulkan sur cette carte (voir le journal)"},
    Entry{"The CUDA kernels could not be checked: video memory full (see log)",
          "Les noyaux CUDA n'ont pas pu être vérifiés : mémoire vidéo pleine (voir le journal)"},
    Entry{"The CUDA kernels are not checked: \"Check the kernels\" is off",
          "Les noyaux CUDA ne sont pas vérifiés : « Vérifier les noyaux » est décoché"},
    Entry{
        "Our CUDA kernels were refused on this card and Vulkan cannot take over: playing without the refused "
        "stage (see log)",
        "Nos noyaux CUDA sont refusés sur cette carte et Vulkan ne peut pas prendre le relais : lecture sans "
        "l'étage refusé (voir le journal)"},
    Entry{"The engine did not start: another one plays (see log)",
          "Le moteur n'a pas démarré : un autre joue (voir le journal)"},
    Entry{"Engine unchanged: no other one opens (see log)",
          "Moteur inchangé : aucun autre ne s'ouvre (journal)"},
    Entry{"Engine: {}", "Moteur : {}"},
    Entry{"English", "Anglais"},
    Entry{"Exit fullscreen (f, Esc)", "Quitter le plein écran (f, Échap)"},
    Entry{"Export cancelled", "Export annulé"},
    Entry{"Export done: {} ({} frames, {:.0f} MB, {})", "Export terminé : {} ({} images, {:.0f} Mo, {})"},
    Entry{"Export stopped: {}", "Export arrêté : {}"},
    Entry{"Export finished, but the existing file could not be replaced: the export is saved as {}",
          "Export terminé, mais le fichier existant n'a pas pu être remplacé : l'export est enregistré sous "
          "{}"},
    Entry{"Chapters stored in other files are not played (linked opening or ending)",
          "Les chapitres rangés dans d'autres fichiers ne sont pas joués (générique lié)"},
    Entry{"French", "Français"},
    Entry{"Fullscreen (f)", "Plein écran (f)"},
    Entry{"German", "Allemand"},
    Entry{"Grade off", "Étalonnage désactivé"},
    Entry{"Grade on", "Étalonnage activé"},
    Entry{"Hindi", "Hindi"},
    Entry{"Indonesian", "Indonésien"},
    Entry{"Interface language", "Langue de l'interface"},
    Entry{"Interpolation off", "Interpolation désactivée"},
    Entry{"Interpolation {}", "Interpolation {}"},
    Entry{"Interpolation: Auto", "Interpolation : Auto"},
    Entry{"Italian", "Italien"},
    Entry{"Japanese", "Japonais"},
    Entry{"Keep poses: off", "Warp simple (RIFE)"},
    Entry{"Reuse the middle frame on long pans: on",
          "Réutiliser l'image du milieu sur les longs panoramiques : oui"},
    Entry{"Reuse the middle frame on long pans: off",
          "Réutiliser l'image du milieu sur les longs panoramiques : non"},
    Entry{"Keep poses: on", "Garder les poses (RIFE)"},
    Entry{"Frame pacing: steady", "Cadence : stable"},
    Entry{"Frame pacing: highest rate", "Cadence : maximale"},
    Entry{"Korean", "Coréen"},
    Entry{"Language", "Langue"},
    Entry{"Malay", "Malais"},
    Entry{"Mute (m)", "Couper le son (m)"},
    Entry{"Muted", "Muet"},
    Entry{"Next chapter (Page Up)", "Chapitre suivant (Page précédente)"},
    Entry{"No credits chapter here", "Pas de chapitre de générique ici"},
    Entry{"Not a video or subtitles: {}", "Ni une vidéo ni des sous-titres : {}"},
    Entry{"No next episode in this folder", "Pas d'épisode suivant dans ce dossier"},
    Entry{"No previous episode in this folder", "Pas d'épisode précédent dans ce dossier"},
    Entry{"Off", "Désactivé"},
    Entry{"Pause", "Pause"},
    Entry{"Pause ({})", "Pause ({})"},
    Entry{"Play", "Lecture"},
    Entry{"Play ({})", "Lecture ({})"},
    Entry{"Space", "espace"},
    Entry{"Polish", "Polonais"},
    Entry{"Portuguese", "Portugais"},
    Entry{"Previous chapter (Page Down)", "Chapitre précédent (Page suivante)"},
    Entry{"Resumed at {}", "Reprise à {}"},
    Entry{"Russian", "Russe"},
    Entry{"Scaler: {}, deband {}", "Filtre : {}, débandage {}"},
    Entry{"Settings (p)", "Paramètres (p)"},
    Entry{"Settings > Video > General offers \"Retry\" to prepare the stage again.",
          "Paramètres > Vidéo > Général propose « Réessayer » pour préparer l'étage à nouveau."},
    Entry{"Spanish", "Espagnol"},
    Entry{"Statistics hidden", "Statistiques masquées"},
    Entry{"Statistics shown", "Statistiques affichées"},
    Entry{"Subtitle delay: {} ms", "Décalage des sous-titres : {} ms"},
    Entry{"Subtitle size: {} %", "Taille des sous-titres : {} %"},
    Entry{"Subtitle track refused", "Piste de sous-titres refusée"},
    Entry{"Subtitles", "Sous-titres"},
    Entry{"Subtitles (j)", "Sous-titres (j)"},
    Entry{"Subtitles off", "Sous-titres désactivés"},
    Entry{"Subtitles refused ({}): {}", "Sous-titres refusés ({}) : {}"},
    Entry{"Subtitles: {}", "Sous-titres : {}"},
    Entry{"CUDA: one compute lane, not enough free video memory",
          "CUDA : une seule voie de calcul, mémoire vidéo libre insuffisante"},
    Entry{"Thai", "Thaï"},
    Entry{"The display is on another graphics card than the one rendering: switch the laptop to dGPU only "
          "mode for G-SYNC and lower latency",
          "L'écran est branché sur une autre carte graphique que celle du rendu : passez le portable en mode "
          "« dGPU seul » pour le G-SYNC et moins de latence"},
    Entry{"Track {}", "Piste {}"},
    Entry{"Turkish", "Turc"},
    Entry{"Ukrainian", "Ukrainien"},
    Entry{"Unmute (m)", "Rétablir le son (m)"},
    Entry{"Update {} available (Settings > General > Application)",
          "Mise à jour {} disponible (Paramètres > Général > Application)"},
    Entry{"Vietnamese", "Vietnamien"},
    Entry{"Volume {} %", "Volume {} %"},
    Entry{"no", "non"},
    Entry{"off", "non"},
    Entry{"on", "oui"},
    Entry{"track {}", "piste {}"},
    Entry{"{} does not open on this GPU: {} stays active",
          "{} ne s'ouvre pas sur ce GPU : {} reste en service"},
};

}  // namespace

std::span<const Entry> french_player() {
  return kPlayer;
}

std::span<const Entry> french_entries() {
  static const std::vector<Entry> all = [] {
    std::vector<Entry> merged;
    for (const auto part :
         {french_player(), french_settings(), french_image(), french_sound(), french_system(),
          french_wizard(), french_messages(), french_stats(), french_visible(), french_menu()})
      merged.insert(merged.end(), part.begin(), part.end());
    return merged;
  }();
  return all;
}

}  // namespace kirari::app::play::i18n
