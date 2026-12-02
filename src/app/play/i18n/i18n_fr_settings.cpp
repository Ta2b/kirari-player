// Table française des pages de réglages (i18n_fr.h) : libellés des onglets et des encadrés, codecs de
// l'export, calibration. Chaque entrée : (clé anglaise, français).
#include <array>

#include "app/play/i18n/i18n_fr.h"

namespace kirari::app::play::i18n {
namespace {

constexpr std::array kSettingsPages{
    Entry{" · RIFE (auto Instant)", " · RIFE (auto Instantané)"},
    Entry{" · no interpolation", " · sans interpolation"},
    Entry{" · Quality models", " · modèles de Qualité"},
    Entry{"Display peak", "Pic de l'écran"},
    Entry{"SPAN off", "SPAN coupé"},
    Entry{"Apply", "Appliquer"},
    Entry{"System ({})", "Système ({})"},
    Entry{
        "System follows the language of the computer when the player has it, English otherwise. The change "
        "shows at once.",
        "Système suit la langue de l'ordinateur quand le lecteur l'a, l'anglais sinon. Le changement se voit "
        "tout de suite."},
    Entry{"HEVC 10-bit", "HEVC 10 bits"},
    Entry{"AV1 10-bit", "AV1 10 bits"},
    Entry{"H.264 8-bit", "H.264 8 bits"},
    Entry{"FFV1 4:2:0 10-bit, lossless codec", "FFV1 4:2:0 10 bits, sans perte du codec"},
    Entry{"Very high quality", "Très haute qualité"},
    Entry{"High quality", "Haute qualité"},
    Entry{"Standard quality", "Qualité standard"},
    Entry{"Calibration done: no setting held the target, the lightest is kept ({}).",
          "Calibration terminée : aucun réglage ne tient la cadence visée, le plus léger est gardé ({})."},
    Entry{"working resolution {}p instead of {}p", "résolution de travail {}p au lieu de {}p"},
    Entry{"no interpolation", "sans interpolation"},
    Entry{"Calibration done: full quality kept, {:.1f} of {:.0f} frames per second measured.",
          "Calibration terminée : pleine qualité gardée, {:.1f} images par seconde mesurées sur {:.0f} "
          "visées."},
    Entry{"Calibration done: {} to hold {:.1f} of {:.0f} frames per second.",
          "Calibration terminée : {} pour tenir {:.1f} images par seconde sur {:.0f} visées."},
    Entry{"The next heavier setting lost {:.1f} % of its frames in this test.",
          "Le réglage juste au-dessus perdait {:.1f} % de ses images à ce banc."},
    Entry{"Cancel##calibration", "Annuler##calibration"},
    Entry{"Interpolation runs in Auto Instant mode. The working resolution goes up to the 1080p of the test "
          "sequence; SPAN doubles it.",
          "L'interpolation tourne en mode auto Instantané. La résolution de travail monte jusqu'à 1080p, la "
          "hauteur de la séquence d'essai ; SPAN la double."},
    Entry{"Measured by an older version: Auto keeps its estimate. Run the calibration again.",
          "Mesuré par une version plus ancienne : Auto garde son estimation. Refaites la calibration."},
    Entry{"Measured with another engine: Auto keeps its estimate. Run the calibration again.",
          "Mesuré avec un autre moteur : Auto garde son estimation. Refaites la calibration."},
    Entry{
        "Measured on another card or display: Auto keeps its estimate. Run the calibration again.",
        "Mesuré sur une autre carte ou un autre écran : Auto garde son estimation. Refaites la calibration."},
    Entry{"The graphics driver changed since this measure: run the calibration again to refresh it.",
          "Le pilote graphique a changé depuis cette mesure : refaites la calibration pour la rafraîchir."},
    Entry{"No calibration yet: the settings are an estimate from the card.",
          "Pas encore de calibration : les réglages sont estimés d'après la carte."},
    Entry{"Measured on battery: Auto keeps its estimate. Run the calibration again plugged in.",
          "Mesuré sur batterie : Auto garde son estimation. Refaites la calibration sur secteur."},
    Entry{"Run the calibration", "Lancer la calibration"},
    Entry{"Run the calibration again", "Refaire la calibration"},
    Entry{"SPAN: {} in FP16 · RIFE: {}", "SPAN : {} en FP16 · RIFE : {}"},
    Entry{"Testing settings on a very demanding sequence: 5 minutes, up to 40 with TensorRT (it builds its "
          "engines).",
          "Essai des réglages sur une séquence très éprouvante : 5 minutes, jusqu'à 40 avec TensorRT (il "
          "construit "
          "ses moteurs)."},
    Entry{"The calibration failed: {}", "La calibration a échoué : {}"},
    Entry{"holds", "tient"},
    Entry{"unknown", "inconnu"},
    Entry{"Downscale", "Réduction"},
    Entry{"Upscale", "Agrandissement"},
    Entry{"1% low", "1 % low"},
    Entry{"{:.1f} % lost", "{:.1f} % d'images perdues"},
    Entry{"Green: recommended, with margin. Orange: holds just barely, or misses a little. Red: this "
          "machine cannot keep up.",
          "Vert : recommandé, avec de la marge. Orange : tient de justesse, ou rate de peu. Rouge : la "
          "machine ne suit pas."},
    Entry{"{} · {} · display {}p", "{} · {} · écran {}p"},
    Entry{" ; playback resumes at the same spot", " ; la lecture reprend au même endroit"},
    Entry{"After SPAN (fastest)", "Après SPAN (le plus rapide)"},
    Entry{"All statistics (Tab)", "Toutes les statistiques (Tab)"},
    Entry{"Application", "Application"},
    Entry{"Audio language", "Langue audio"},
    Entry{"Auto (after SPAN above 1080p or from ×3)", "Auto (après SPAN au-dessus de 1080p ou dès ×3)"},
    Entry{"Auto (from the display)", "Auto (selon l'écran)"},
    Entry{"Interface size", "Taille de l'interface"},
    Entry{"Automatic", "Automatique"},
    Entry{"Autoplay next episode", "Lire l'épisode suivant"},
    Entry{"Balance", "Équilibre"},
    Entry{"Before SPAN (best quality)", "Avant SPAN (qualité maximale)"},
    Entry{"Colors", "Couleurs"},
    Entry{"Look unreadable: {}", "Look illisible : {}"},
    Entry{"All settings", "Tous les réglages"},
    Entry{"Every setting goes back to its default. This cannot be undone.",
          "Tous les réglages reviennent à leur valeur par défaut. Impossible à annuler."},
    Entry{"Yes, reset everything", "Oui, tout réinitialiser"},
    Entry{"Keep my settings", "Garder mes réglages"},
    Entry{"Reset all settings", "Tout réinitialiser"},
    Entry{"Undo", "Annuler"},
    Entry{"Redo", "Rétablir"},
    Entry{"Contrast", "Contraste"},
    Entry{"Custom", "Personnalisé"},
    Entry{"Debanding", "Débandage"},
    Entry{"Deep blacks", "Noirs profonds"},
    Entry{"Discard changes", "Abandonner les changements"},
    Entry{"Display {:.0f} Hz", "Écran {:.0f} Hz"},
    Entry{"Display: ", "Écran : "},
    Entry{"EWA Lanczos", "EWA Lanczos"},
    Entry{"EWA Lanczos sharp", "EWA Lanczos net"},
    Entry{"Economy", "Économe"},
    Entry{"Engines", "Moteurs"},
    Entry{"Exact position", "Position exacte"},
    Entry{"Experimental", "Expérimental"},
    Entry{"The export is not finished yet: a file can come out wrong or the export can stop.",
          "L'export n'est pas encore au point : un fichier peut sortir faux ou l'export s'arrêter."},
    Entry{"Export", "Export"},
    Entry{"Replace the file and export", "Remplacer le fichier et exporter"},
    Entry{"Fast", "Rapide"},
    Entry{"Fastest", "Le plus rapide"},
    Entry{"Finest", "Le plus fin"},
    Entry{"Frames", "Images"},
    Entry{"From the file", "Selon le fichier"},
    Entry{"Sharpness", "Netteté"},
    Entry{"Film grain", "Grain"},
    Entry{"Film grain: {} %", "Grain : {} %"},
    Entry{"Sharpness: {} %", "Netteté : {} %"},
    Entry{"Video", "Vidéo"},
    Entry{"Display", "Affichage"},
    Entry{"Auto ({})", "Auto ({})"},
    Entry{"Auto (calibrated)", "Auto (calibré)"},
    Entry{"General", "Général"},
    Entry{"HDR output", "Sortie HDR"},
    Entry{"Hide the bar when paused (burn-in)", "Masquer la barre en pause (marquage)"},
    Entry{"Interpolation", "Interpolation"},
    Entry{"None", "Aucun"},
    Entry{"Normal", "Normal"},
    Entry{"Nothing changes until \"Start\".", "Rien ne change avant « Commencer »."},
    Entry{"On", "Activé"},
    Entry{"On-screen statistics", "Statistiques à l'écran"},
    Entry{"Output", "Sortie"},
    Entry{"Peak (nits)", "Pic (nits)"},
    Entry{"Pipeline", "Chaîne"},
    Entry{"Playback", "Lecture"},
    Entry{"Preset", "Préréglage"},
    Entry{"Quality", "Qualité"},
    Entry{"Recommended", "Recommandé"},
    Entry{"Run the wizard again", "Relancer l'assistant"},
    Entry{"Report a problem", "Signaler un problème"},
    Entry{"Copies the version, the system, the graphics card, the preset and the end of the log (and the one "
          "before it after a crash), with only the file names of your videos, then opens the report page. "
          "Paste the report there.",
          "Copie la version, le système, la carte graphique, le préréglage et la fin du journal (et celui "
          "d'avant après un plantage), avec le seul nom des fichiers de vos vidéos, puis ouvre la page de "
          "signalement. Collez-y le rapport."},
    Entry{"Report copied. Paste it into the page that opened.",
          "Rapport copié. Collez-le dans la page qui s'est ouverte."},
    Entry{"Report copied. Open {} and paste it there.", "Rapport copié. Ouvrez {} et collez-le."},
    Entry{"SDR", "SDR"},
    Entry{"SPAN reloads (built the first time for this size)",
          "SPAN est rechargé (construit la première fois pour cette taille)"},
    Entry{"SPAN switches to {} (built the first time for this size)",
          "SPAN passe en {} (construit la première fois pour cette taille)"},
    Entry{"Highlights", "Éclats"},
    Entry{"Limit rapid flashes", "Limiter les flashs rapides"},
    Entry{"Skin from faces (test)", "Peau des visages (essai)"},
    Entry{"Enhance local glows", "Renforcer les lueurs locales"},
    Entry{"Gives more room to glows that stand out from their surroundings. Applies to playback "
          "and export.",
          "Donne plus de marge aux lueurs qui ressortent de leur voisinage. S’applique en lecture et à "
          "l’export."},
    Entry{"Combined GridNet output (test)", "Sortie GridNet combinée (essai)"},
    Entry{"Combines the last two GridNet convolutions on a verified model. Turning it off "
          "restores the PixelShuffle output path.",
          "Combine les deux dernières convolutions de GridNet sur un modèle vérifié. Décocher rétablit la "
          "sortie PixelShuffle."},
    Entry{"Fast GMFlow (test)", "GMFlow rapide (essai)"},
    Entry{"Tries the faster motion estimator for GMFSS. Motion can differ slightly. "
          "Turning it off restores the stricter quality check.",
          "Essaie l’estimateur de mouvement rapide de GMFSS. Le mouvement peut différer légèrement. "
          "Décocher rétablit le contrôle de qualité strict."},
    Entry{"Direct GMFSS splats (test)", "Projections GMFSS directes (essai)"},
    Entry{"Writes the warped features directly into GridNet on compatible NVIDIA RTX 40 "
          "cards at 1080p. Turning it off restores the separate layout conversion.",
          "Écrit les caractéristiques déformées directement dans GridNet sur les NVIDIA RTX 40 "
          "compatibles en 1080p. Décocher rétablit la conversion séparée de leur disposition."},
    Entry{"Native DistilDRBA final block (test)", "Dernier bloc DistilDRBA natif (essai)"},
    Entry{"Always use native CUDA", "Toujours utiliser CUDA natif"},
    Entry{
        "RIFE, DistilDRBA and GMFSS already run on our own CUDA kernels. Without this option, "
        "the player still builds the TensorRT plans of these models the first time (a few "
        "minutes per model and size): it compares our kernels against them when loading and "
        "falls back on them if our kernels are refused. With it, the weights go straight "
        "into our kernels: no build, no waiting at first launch, but no TensorRT fallback "
        "either. DistilDRBA needs Balanced precision and a 1920×1088 input; with a 1080p "
        "video, turn off 720p motion estimation.",
        "RIFE, DistilDRBA et GMFSS tournent déjà sur nos propres noyaux CUDA. Sans cette option, le lecteur "
        "construit quand même les plans TensorRT de ces modèles la première fois (quelques minutes par "
        "modèle "
        "et par taille) : il s’en sert au chargement pour vérifier nos noyaux, et comme secours si nos "
        "noyaux "
        "sont refusés. Avec elle, les poids vont directement dans nos noyaux : aucune construction, aucune "
        "attente au premier lancement, mais plus de secours TensorRT. DistilDRBA demande le cran Équilibre "
        "et "
        "une entrée de 1920×1088 ; sur une vidéo 1080p, désactivez l’estimation du mouvement en 720p."},
    Entry{"Tries the CUDA Winograd final block after a quality and speed check. Turning it off "
          "uses TensorRT for that block.",
          "Essaie le dernier bloc Winograd CUDA après contrôle de la qualité et de la vitesse. "
          "Décocher utilise TensorRT pour ce bloc."},
    Entry{"Packed 4K RIFE warp (test)", "Warp RIFE 4K compact (essai)"},
    Entry{"Speeds up cubic 4K warping with RIFE at ×3 and above on RTX 40 GPUs. "
          "Uses up to 127 MiB of extra video memory and keeps the same pixels.",
          "Accélère le warp cubique 4K avec RIFE à partir de ×3 sur les RTX 40. "
          "Utilise jusqu’à 127 Mio de mémoire vidéo supplémentaire et conserve les mêmes pixels."},
    Entry{"Sharp1 Performance Winograd (test)", "Sharp1 Performance Winograd (essai)"},
    Entry{"Tries selective Winograd for the verified Sharp1 Performance FP16 model at 1080p. "
          "Turning it off restores direct convolution.",
          "Essaie Winograd sur certaines couches du modèle Sharp1 Performance FP16 vérifié en 1080p. "
          "Décocher rétablit la convolution directe."},
    Entry{"Surface white", "Blanc des surfaces"},
    Entry{"Saturation", "Saturation"},
    Entry{"Scaler", "Filtre"},
    Entry{"Settings", "Paramètres"},
    Entry{"Size", "Taille"},
    Entry{"Statistics", "Statistiques"},
    Entry{"Steady frame rate (VRR flicker)", "Cadence fixe (scintillement VRR)"},
    Entry{"Subtitle language", "Langue des sous-titres"},
    Entry{"Delay (ms)", "Décalage (ms)"},
    Entry{"This machine", "Cette machine"},
    Entry{"Threshold (code steps)", "Seuil (pas de code)"},
    Entry{"To apply: {}. Closing the panel discards these changes.",
          "À appliquer : {}. Fermer le panneau abandonne ces changements."},
    Entry{"Tracks", "Pistes"},
    Entry{"True black", "Noir absolu"},
    Entry{"Ultra", "Ultra"},
    Entry{"Unknown graphics card", "Carte graphique inconnue"},
    Entry{"Upscaling", "Agrandissement"},
    Entry{"Video memory", "Mémoire vidéo"},
    Entry{"Debugging", "Débogage"},
    Entry{"Show held and cut pairs", "Montrer les paires tenues et coupées"},
    Entry{"fused DistilDRBA (four engines, built the first time for this size)",
          "DistilDRBA fusionné (quatre moteurs, construits la première fois pour cette taille)"},
    Entry{"fused RIFE (six engines, built the first time for this size)",
          "RIFE fusionné (six moteurs, construits la première fois pour cette taille)"},
    Entry{"libplacebo default", "Défaut de libplacebo"},
    Entry{"the RIFE model loads (built the first time for this size)",
          "le modèle RIFE est chargé (construit la première fois pour cette taille)"},
    Entry{"the interpolation engine changes", "le moteur d'interpolation change"},
    Entry{"the interpolation warp turns Catmull-Rom", "le warp de l'interpolation passe en Catmull-Rom"},
    Entry{"the interpolation warp turns bilinear", "le warp de l'interpolation repasse en bilinéaire"},
    Entry{"motion is estimated at 720p", "le mouvement est estimé en 720p"},
    Entry{"motion is estimated at the working size", "le mouvement est estimé à la taille de travail"},
    Entry{"slow pans follow the motion of the whole picture",
          "les panoramiques lents suivent le mouvement de l'image entière"},
    Entry{"slow pans follow the interpolation motion alone",
          "les panoramiques lents suivent le seul mouvement de l'interpolation"},
    Entry{"held drawings are smoothed (frames read ahead)",
          "les dessins tenus sont lissés (images lues en avance)"},
    Entry{"held drawings keep their rhythm", "les dessins tenus gardent leur rythme"},
    Entry{"fast motion is estimated at half size (second engine)",
          "les mouvements rapides sont estimés à demi-taille (second moteur)"},
    Entry{"fast motion is estimated at full size", "les mouvements rapides sont estimés en pleine taille"},
    Entry{"GMFSS estimates motion at half size", "GMFSS estime le mouvement à demi-taille"},
    Entry{"GMFSS estimates motion at full size", "GMFSS estime le mouvement à pleine taille"},
    Entry{"the frame ring grows for this interpolation",
          "l'anneau d'images s'agrandit pour cette interpolation"},
    Entry{"the interpolation engine loads (built the first time for this size)",
          "le moteur d'interpolation est chargé (construit la première fois pour cette taille)"},
    Entry{"the output device changes", "l'appareil de sortie change"},
    Entry{"the working resolution changes", "la résolution de travail change"},
    Entry{"warp order follows the output", "l'ordre du warp suit la sortie"},
    Entry{"warp runs after SPAN", "le warp passe après SPAN"},
    Entry{"warp runs before SPAN", "le warp passe avant SPAN"},
    Entry{"whole DistilDRBA instead of fused DistilDRBA",
          "DistilDRBA entier à la place du DistilDRBA fusionné"},
    Entry{"whole RIFE instead of fused RIFE", "RIFE entier à la place du RIFE fusionné"},
    Entry{"{} switches to {} (built the first time for this size)",
          "{} passe en {} (construit la première fois pour cette taille)"},
    Entry{"{} cannot be read: this session starts from the default settings and does not change the file",
          "{} ne peut pas être lu : la séance part des réglages par défaut et ne touche pas au fichier"},
    Entry{"Invalid settings in play.toml went back to their default: {}",
          "Réglages invalides de play.toml remis à leur défaut : {}"},
    Entry{"Settings cannot be saved: {}", "Les réglages ne peuvent pas être enregistrés : {}"},
};

}  // namespace

std::span<const Entry> french_settings() {
  return kSettingsPages;
}

}  // namespace kirari::app::play::i18n
