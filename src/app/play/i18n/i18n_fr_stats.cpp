// French table of the on-screen statistics, the export in progress, true black and home (i18n_fr.h). Each
// entry: (English key, French).
#include <array>

#include "app/play/i18n/i18n_fr.h"

namespace kirari::app::play::i18n {
namespace {

constexpr std::array kStatsTexts{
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
    Entry{"True black: no effect here (grading off, or HDR output without a path).",
          "Noir absolu : sans effet ici (étalonnage coupé, ou sortie HDR sans voie)."},
    Entry{"True black: off.", "Noir absolu : coupé."},
    Entry{"True black: the ramp does not rise, nothing changed.",
          "Noir absolu : la rampe ne monte pas, rien n'est changé."},
    Entry{"Video ({})", "Vidéo ({})"},
    Entry{"Upscaled and interpolated anime in real time", "Anime agrandi et interpolé en temps réel"},
    Entry{"Videos", "Vidéos"},
    Entry{"audio missing: the display clock leads", "audio absent : l'horloge de l'écran mène"},
    Entry{"frame {} (σ {}) · render {} · skipped {}{}", "image {} (σ {}) · rendu {} · sautées {}{}"},
    Entry{"frame times {}", "temps par image {}"},
    Entry{"no upscaling · {}", "sans agrandissement · {}"},
    Entry{"smoothness {}{} fps · missed {}{} · p95 delay {}{}",
          "fluidité {}{} i/s · manquées {}{} · retard p95 {}{}"},
    Entry{"video memory {:.0f} / {:.0f} MiB", "mémoire vidéo {:.0f} / {:.0f} Mio"},
    Entry{"{} frames · {:.1f} fps · elapsed {} · left ~{}", "{} images · {:.1f} i/s · écoulé {} · reste ~{}"},
    Entry{"{} {}: {} pairs, {} interpolated, {} held drawings, {} cuts, {} late",
          "{} {} : {} paires, {} interpolées, {} dessins tenus, {} coupes, {} en retard"},
    Entry{"{}x{} at {} fps · {}", "{}x{} à {} i/s · {}"},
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
