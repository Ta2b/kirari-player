// French table of the on-screen statistics, the export in progress, true black and home (i18n_fr.h). Each
// entry: (English key, French).
#include <array>

#include "app/play/i18n/i18n_fr.h"

namespace kirari::app::play::i18n {
namespace {

constexpr std::array kStatsTexts{
    Entry{":", "\u00A0:"},
    Entry{"Decoder", "Décodeur"},
    Entry{"Format", "Format"},
    Entry{"Channels", "Canaux"},
    Entry{"Sample rate", "Échantillonnage"},
    Entry{"none", "aucun"},
    Entry{"none, host clock", "aucun, horloge hôte"},
    Entry{"Chapter", "Chapitre"},
    Entry{"Factor", "Facteur"},
    Entry{"Pairs", "Paires"},
    Entry{"Interpolated", "Interpolées"},
    Entry{"Cuts", "Coupes"},
    Entry{"Late", "En retard"},
    Entry{"Refresh rate", "Fréquence"},
    Entry{"{:.2f} Hz", "{:.2f} Hz"},
    Entry{"{:.3f} fps", "{:.3f} FPS"},
    Entry{"{}{} fps", "{}{} FPS"},
    Entry{"Missed", "Manquées"},
    Entry{"Skipped", "Sautées"},
    Entry{"Frame time", "Temps par image"},
    Entry{"Render", "Rendu"},
    Entry{"Delay (p95)", "Retard (p95)"},
    Entry{"Recent frames", "Dernières images"},
    Entry{"Temperature", "Température"},
    Entry{"Power", "Puissance"},
    Entry{"Clock", "Horloge"},
    Entry{"Throttled", "Bridée"},
    Entry{"{:.1f} / {:.1f} GB", "{:.1f} / {:.1f} Go"},
    Entry{"Errors", "Erreurs"},
    Entry{" (+ {} cuts and held drawings)", " (+ {} coupes et dessins tenus)"},
    Entry{" fused", " fusionné"},
    Entry{" · Direct CUDA", " · CUDA direct"},
    Entry{" · full: the driver may spill into system memory",
          " · pleine : le pilote peut déborder en mémoire système"},
    Entry{" · locked to the display {:+.3f} %", " · calée sur l'écran {:+.3f} %"},
    Entry{" · service gap ", " · écart service "},
    Entry{"Kirari is in \"Open with\" ({}). To make it the default: \"Make this the default player\" in "
          "Settings > General > Application, or xdg-mime default {}{}",
          "Kirari figure dans « Ouvrir avec » ({}). Pour en faire le lecteur par défaut : « Faire de ce "
          "lecteur "
          "le lecteur par défaut » dans Paramètres > Général > Application, ou xdg-mime default {}{}"},
    Entry{
        "Kirari is in \"Open with\". To make it the default: \"Make this the default player\" in Settings > "
        "General > Application, or Settings > Apps > Default apps > {}.",
        "Kirari figure dans « Ouvrir avec ». Pour en faire le lecteur par défaut : « Faire de ce lecteur le "
        "lecteur par défaut » dans Paramètres > Général > Application, ou Paramètres > Applications > "
        "Applications par défaut > {}."},
    Entry{"All files", "Tous les fichiers"},
    Entry{"Exporting · Esc to cancel", "Export en cours · Échap pour annuler"},
    Entry{"Press Esc again to cancel the export and delete the file",
          "Appuyez encore sur Échap pour annuler l'export et effacer le fichier"},
    Entry{"After the export: {}", "Après l'export : {}"},
    Entry{"Stop the export? The file being written will be deleted.",
          "Arrêter l'export ? Le fichier en cours d'écriture sera effacé."},
    Entry{"Stop the export", "Arrêter l'export"},
    Entry{"Continue", "Continuer"},
    Entry{"True black: 0 below {:.4f} nit, toe up to {:.4f} nit (source black was {:.4f} nit).",
          "Noir absolu : 0 sous {:.4f} nit, pied jusqu'à {:.4f} nit (noir de la source à {:.4f} nit avant)."},
    Entry{"True black: cannot measure (see the log).", "Noir absolu : mesure impossible (voir le journal)."},
    Entry{"True black: no effect here (grading off, or HDR source).",
          "Noir absolu : sans effet ici (étalonnage coupé, ou source HDR)."},
    Entry{"True black: off.", "Noir absolu : coupé."},
    Entry{"True black: the ramp does not rise, nothing changed.",
          "Noir absolu : la rampe ne monte pas, rien n'est changé."},
    Entry{"Video ({})", "Vidéo ({})"},
    Entry{"Upscaled and interpolated anime in real time", "Anime agrandi et interpolé en temps réel"},
    Entry{"Videos", "Vidéos"},
    Entry{"audio missing: the display clock leads", "audio absent : l'horloge de l'écran mène"},
    Entry{"no upscaling", "sans agrandissement"},
    Entry{"{} frames · {:.1f} fps · elapsed {} · left ~{}", "{} images · {:.1f} FPS · écoulé {} · reste ~{}"},
    Entry{"{}x{} at {} fps · {}", "{}x{} à {} FPS · {}"},
    Entry{"{} · {:.0f} MB", "{} · {:.0f} Mo"},
    Entry{"{:.0f} MB", "{:.0f} Mo"},
    Entry{"free", "libre"},
    Entry{"Finishing the export", "Finalisation de l'export"},
    Entry{"Analyzing the shots · Esc to cancel", "Analyse des plans · Échap pour annuler"},
    Entry{"Press Esc again to cancel the export", "Appuyez encore sur Échap pour annuler l'export"},
    Entry{"Playback goes on after an error: {}", "La lecture continue après une erreur : {}"},
};

}  // namespace

std::span<const Entry> french_stats() {
  return kStatsTexts;
}

}  // namespace kirari::app::play::i18n
