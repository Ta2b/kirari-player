// French table of the messages (i18n_fr.h): playback stops, default player, updates, benchmark, engine
// installation, stages in fallback, Discord activity. Each entry: (English key, French).
#include <array>

#include "app/play/i18n/i18n_fr.h"

namespace kirari::app::play::i18n {
namespace {

constexpr std::array kMessages{
    Entry{"\"{}\" stopped: {}", "« {} » s'est arrêtée : {}"},
    Entry{"\"{}\" stops at {} of {}: the file may be incomplete",
          "« {} » s'arrête à {} sur {} : le fichier est peut-être incomplet"},
    Entry{"Playback stopped: {}.", "La lecture s'est arrêtée : {}."},
    Entry{"Details in {}", "Détails dans {}"},
    // The Discord activity (discord_presence.h).
    Entry{"Paused", "En pause"},
    Entry{"Season {} · ", "Saison {} · "},
    Entry{"Episode {}", "Épisode {}"},
    Entry{"Movie", "Film"},
    Entry{"The player could not restart: open it again.", "Le lecteur n'a pas pu se relancer : rouvrez-le."},
    Entry{"The player stopped on an internal error.", "Le lecteur s'est arrêté sur une erreur interne."},
    Entry{"  {:<24} {:>5.1f} % lost, p95 delay {:>6.1f} ms, frame {:>6.1f} ms (p95 {:>6.1f}), compositing "
          "{:>5.1f} ms: {}\n",
          "  {:<24} {:>5.1f} % perdues, retard p95 {:>6.1f} ms, image {:>6.1f} ms (p95 {:>6.1f}), "
          "composition {:>5.1f} ms : {}\n"},
    Entry{"  {:<8} {:>5} presentations, {:>5.1f} % lost, p95 delay {:>6.1f} ms: {}\n",
          "  {:<8} {:>5} présentations, {:>5.1f} % perdues, retard p95 {:>6.1f} ms : {}\n"},
    Entry{"Kirari is no longer in \"Open with\".", "Kirari ne figure plus dans « Ouvrir avec »."},
    Entry{"Kirari is now the video player (mkv, mp4, webm, avi, mov…).",
          "Kirari est maintenant le lecteur des vidéos (mkv, mp4, webm, avi, mov…)."},
    Entry{"Kirari was not registered: nothing to remove.", "Kirari n'était pas inscrit : rien à retirer."},
    Entry{
        "Kirari.app already declares the videos it opens. To make it the default: right-click a video > Get "
        "Info > Open with: Kirari > Change All.",
        "Kirari.app déclare déjà les vidéos qu'il ouvre. Pour en faire le lecteur par défaut : clic droit "
        "sur "
        "une vidéo > Lire les informations > Ouvrir avec : Kirari > Tout modifier."},
    Entry{"At p95, \"{}\" is lighter by {:.1f} ms per frame.\n",
          "Au p95, « {} » est plus légère de {:.1f} ms par image.\n"},
    Entry{"Preparing the compute engines: the first time only, it can take a few minutes.",
          "Préparation des moteurs de calcul : la première fois seulement, cela peut prendre quelques "
          "minutes."},
    Entry{"Card: {}\n", "Carte : {}\n"},
    Entry{"Card: {} (driver {})\nEstimated level: {}\n", "Carte : {} (pilote {})\nNiveau estimé : {}\n"},
    Entry{"Exploration: the machine holds a working height of {}p.\n",
          "Exploration : la machine tient une hauteur de travail de {}p.\n"},
    Entry{"Exploration: the machine holds the {} model.\n", "Exploration : la machine tient le modèle {}.\n"},
    Entry{"If this is the first time on this PC, building the engines can take several minutes.",
          "Si c'est la première fois sur ce PC, la construction des moteurs peut prendre plusieurs minutes."},
    Entry{"Level kept: {}\n", "Niveau gardé : {}\n"},
    Entry{"On macOS the registration follows Kirari.app: remove it by trashing the app.",
          "Sous macOS, l'inscription suit Kirari.app : pour la retirer, mettez l'app à la corbeille."},
    Entry{"Only \"{}\" holds.\n", "Seule « {} » tient.\n"},
    Entry{"Open a video", "Ouvrir une vidéo"},
    Entry{"The file dialog could not open: drop a video on this window instead.",
          "La boîte d'ouverture n'a pas pu s'ouvrir : déposez plutôt une vidéo sur cette fenêtre."},
    Entry{"the latest release has no update manifest: check the releases page",
          "la dernière release n'a pas de manifeste de mise à jour : voir la page des releases"},
    Entry{"Pick the video in the open window.", "Choisissez la vidéo dans la fenêtre ouverte."},
    Entry{"Settings opened on {}: \"Set default\" at the top of the page, or one type at a time.",
          "Paramètres ouverts sur {} : « Définir par défaut » en haut de la page, ou un type à la fois."},
    Entry{"Shortcut ignored: {}", "Raccourci ignoré : {}"},
    Entry{"user.toml is invalid (line {}): default shortcuts",
          "user.toml est invalide (ligne {}) : raccourcis par défaut"},
    Entry{"user.toml cannot be read: default shortcuts",
          "user.toml ne peut pas être lu : raccourcis par défaut"},
    Entry{"Step {} of {}: {}", "Étape {} sur {} : {}"},
    Entry{"Test {} could not start: {}", "L'essai {} n'a pas pu démarrer : {}"},
    Entry{"Test {} produced nothing: it ended without readable measurements{}{}",
          "L'essai {} n'a rien rendu : il s'est terminé sans mesures lisibles{}{}"},
    Entry{"Test {} produced nothing: {}", "L'essai {} n'a rien rendu : {}"},
    Entry{"Test {}/4: {}", "Essai {}/4 : {}"},
    Entry{"The \"{}\" settings were not tested: their engines take long to build. Run the optimization again "
          "to continue.",
          "Les réglages « {} » n'ont pas été testés : leurs moteurs sont longs à construire. Relancez "
          "l'optimisation pour continuer."},
    Entry{"The player is up to date", "Le lecteur est à jour"},
    Entry{"A test ran on another engine than the first one: it is not counted.",
          "Un essai a joué sur un autre moteur que le premier : il n'est pas compté."},
    Entry{"This display shows no interpolated frame: nothing above the card's estimate is kept.",
          "Cet écran ne montre aucune image interpolée : rien n'est retenu au-dessus de l'estimation de la "
          "carte."},
    Entry{"The search for a finer picture is left to the next optimization: the engines were just built.",
          "La recherche d'une image plus fine est remise à la prochaine optimisation : les moteurs viennent "
          "d'être construits."},
    Entry{
        "Upscaling, interpolation and HDR for anime: adjust the settings here before playback.",
        "Agrandissement, interpolation et HDR pour les animes : réglez les paramètres ici avant la lecture."},
    Entry{"Kirari stopped responding inside the graphics driver and will close. Start it again: it will "
          "present "
          "frames without presentation feedback on this driver.",
          "Kirari ne répond plus dans le pilote graphique et va se fermer. Relancez-le : il présentera les "
          "images sans retour de présentation sur ce pilote."},
    Entry{"Closing the video blocked for a minute (graphics driver, a file on a disk or share that no longer "
          "answers, or subtitles too heavy to draw). Kirari will close: start it again.",
          "La fermeture de la vidéo bloque depuis une minute (pilote graphique, fichier sur un disque ou un "
          "partage qui ne répond plus, ou sous-titres trop lourds à dessiner). Kirari va se fermer : "
          "relancez-le."},
    Entry{"Kirari stopped responding inside the graphics driver and will close. Start it again.",
          "Kirari ne répond plus dans le pilote graphique et va se fermer. Relancez-le."},
    Entry{
        "Kirari stopped responding inside the graphics driver and will close. Start it again: if it freezes "
        "there once more, it will present frames without presentation feedback on this driver.",
        "Kirari ne répond plus dans le pilote graphique et va se fermer. Relancez-le : s'il s'y fige encore "
        "une fois, il présentera les images sans retour de présentation sur ce pilote."},
    Entry{"bench.toml: ", "bench.toml : "},
    Entry{"cannot write the downloaded file", "impossible d'écrire le fichier téléchargé"},
    Entry{"comparison cancelled", "comparaison annulée"},
    Entry{"comparison: a variant produced nothing", "comparaison : une variante n'a rien rendu"},
    Entry{"engine build cancelled", "construction du moteur annulée"},
    Entry{"Engine build cancelled: playing without upscaling",
          "Construction annulée : lecture sans agrandissement"},
    Entry{"Engine build cancelled: playing without interpolation",
          "Construction annulée : lecture sans interpolation"},
    Entry{"Engine build cancelled: playing without temporal stabilization",
          "Construction annulée : lecture sans stabilisation temporelle"},
    Entry{"Upscaling unavailable: playing without it", "Agrandissement indisponible : lecture sans lui"},
    Entry{"Interpolation unavailable: playing without it", "Interpolation indisponible : lecture sans elle"},
    Entry{"Interpolation off: {:.2f} fps is not an anime frame rate",
          "Interpolation coupée : {:.2f} FPS n'est pas une cadence d'anime"},
    Entry{"Source {}x{}: playback crops to {}x{}; export unavailable",
          "Source {}x{} : lecture recadrée à {}x{} ; export indisponible"},
    Entry{"{}x{} → {}x{} (decoder crop)", "{}x{} → {}x{} (recadrage de décodage)"},
    Entry{"software", "logiciel"},
    Entry{"; decoder crop {}x{}", " ; recadrage de décodage {}x{}"},
    Entry{"Interpolation off: GMFSS is too heavy for this graphics card; try DistilDRBA",
          "Interpolation coupée : GMFSS est trop lourd pour cette carte graphique ; essayez DistilDRBA"},
    Entry{"GMFSS is too heavy for this graphics card at this frame rate: DistilDRBA keeps up",
          "GMFSS est trop lourd pour cette carte graphique à cette cadence : DistilDRBA tient"},
    Entry{"Interpolation off: the graphics card cannot keep up",
          "Interpolation coupée : la carte ne suit pas"},
    Entry{"Interpolation is off for this video: the graphics card could not keep up. It comes back with the "
          "next video, with Retry, or when an interpolation setting changes.",
          "L'interpolation est coupée pour cette vidéo : la carte ne suivait pas. Elle revient à la vidéo "
          "suivante, avec Réessayer, ou quand un réglage de l'interpolation change."},
    Entry{"Upscaling: a fallback engine runs", "Agrandissement : un moteur de repli tourne"},
    Entry{"Interpolation: a fallback engine runs", "Interpolation : un moteur de repli tourne"},
    Entry{"Temporal stabilization unavailable: playing without it",
          "Stabilisation temporelle indisponible : lecture sans elle"},
    Entry{"Temporal stabilization: model not found, playing without it",
          "Stabilisation temporelle : modèle introuvable, lecture sans elle"},
    Entry{"GMFSS unavailable: RIFE plays instead", "GMFSS indisponible : RIFE joue à sa place"},
    Entry{"GMFSS NeuFlow v2 needs CUDA: Fortuna Union plays instead",
          "GMFSS NeuFlow v2 demande CUDA : Fortuna Union joue à sa place"},
    Entry{"GMFSS NeuFlow v2 stops at 2560 × 1080: Fortuna Union plays instead",
          "GMFSS NeuFlow v2 s'arrête à 2560 × 1080 : Fortuna Union joue à sa place"},
    Entry{"GMFSS {}: model not found, {} plays instead", "GMFSS {} : modèle introuvable, {} joue à sa place"},
    Entry{"GMFSS: model not found, RIFE plays instead", "GMFSS : modèle introuvable, RIFE joue à sa place"},
    Entry{"(Video > General: Retry)", "(Vidéo > Général : Réessayer)"},
    Entry{"Retry", "Réessayer"},
    Entry{"Paused after sleep", "En pause après la veille"},
    Entry{"The graphics card stopped responding: the player restarted",
          "La carte graphique ne répondait plus : le lecteur a redémarré"},
    Entry{
        "--vk-autotune measures nothing under CUDA: choose Vulkan first (Settings > Video > General)",
        "--vk-autotune ne mesure rien sous CUDA : choisissez d'abord Vulkan (Paramètres > Vidéo > Général)"},
    Entry{"{} unavailable: {} is used, slower (Settings > Video > General)",
          "{} indisponible : {} à sa place, plus lent (Paramètres > Vidéo > Général)"},
    Entry{"{} plays with Vulkan; CUDA needs the RTX card (Settings > Video > General)",
          "{} joue avec Vulkan ; CUDA demande la carte RTX (Paramètres > Vidéo > Général)"},
    Entry{"The player could not start with these options: {}",
          "Le lecteur n'a pas pu démarrer avec ces options : {}"},
    Entry{"{} needs a newer graphics driver: {} is used, slower",
          "{} demande un pilote graphique plus récent : {} à sa place, plus lent"},
    Entry{"curl not found: cannot check for updates",
          "curl introuvable : impossible de vérifier les mises à jour"},
    Entry{"default player: home folder unknown", "lecteur par défaut : dossier personnel inconnu"},
    Entry{"does not hold", "ne tient pas"},
    Entry{"download", "téléchargement"},
    Entry{"download cancelled", "téléchargement annulé"},
    Entry{"download failed (curl code {})", "échec (code curl {})"},
    Entry{"evaluation cancelled", "évaluation annulée"},
    Entry{"failed", "échec"},
    Entry{"file not found on the server", "fichier absent du serveur"},
    Entry{
        "it ran over {} s without finishing, probably still preparing its engines (slow the first time)",
        "il a dépassé {} s sans finir, sans doute encore en train de préparer ses moteurs (long la première "
        "fois)"},
    Entry{"no Internet connection (server name not found)",
          "pas de connexion Internet (nom du serveur introuvable)"},
    Entry{"of preparation", "de préparation"},
    Entry{"of search ({})", "de recherche ({})"},
    Entry{"of the \"{}\" settings", "des réglages « {} »"},
    Entry{"of the \"{}\" variant", "de la variante « {} »"},
    Entry{"or drop a file on this window.", "ou glissez un fichier sur cette fenêtre."},
    Entry{"Continue watching", "Reprendre"},
    Entry{"Undo: {}", "Annuler : {}"},
    Entry{"Redo: {}", "Rétablir : {}"},
    Entry{"{} min left", "reste {} min"},
    Entry{"Stopped at {}", "Arrêtée à {}"},
    Entry{"Remove from the list", "Retirer de la liste"},
    Entry{"Clear history", "Effacer l'historique"},
    Entry{"Clear all positions?", "Effacer toutes les positions ?"},
    Entry{"Keep", "Garder"},
    Entry{"preparing engines and first measurement", "préparation des moteurs et première mesure"},
    Entry{"q: quit", "q : quitter"},
    Entry{"↑ ↓ then Enter: resume, q: quit", "↑ ↓ puis Entrée : reprendre, q : quitter"},
    Entry{"registry: HKCU\\{} (error {})", "registre : HKCU\\{} (erreur {})"},
    Entry{"registry: HKCU\\{}: {} (error {})", "registre : HKCU\\{} : {} (erreur {})"},
    Entry{"searching for a finer picture ({})", "recherche d'une image plus fine ({})"},
    Entry{"secure connection failed (certificate or proxy)",
          "la connexion sécurisée a échoué (certificat ou proxy)"},
    Entry{"testing the \"{}\" settings", "test des réglages « {} »"},
    Entry{"the \"{}\" variant produced nothing", "la variante « {} » n'a rien rendu"},
    Entry{"temporary folder: {}", "dossier temporaire : {}"},
    Entry{"no free name for a temporary folder", "aucun nom libre pour un dossier temporaire"},
    Entry{"the file is larger than expected", "le fichier est plus gros que prévu"},
    Entry{"address refused", "adresse refusée"},
    Entry{"the update manifest is unreadable or incomplete",
          "le manifeste de mise à jour est illisible ou incomplet"},
    Entry{"the manifest signature is wrong: update ignored",
          "la signature du manifeste est fausse : mise à jour ignorée"},
    Entry{"the update manifest has expired: update ignored",
          "le manifeste de mise à jour a expiré : mise à jour ignorée"},
    Entry{"the server refused the download", "le serveur a refusé le téléchargement"},
    Entry{"the server refused the download (HTTP {})", "le serveur a refusé le téléchargement (HTTP {})"},
    Entry{"the test player stopped ({})", "le lecteur de l'essai s'est arrêté ({})"},
    Entry{"the test player stopped abruptly ({})", "le lecteur de l'essai s'est arrêté brutalement ({})"},
    Entry{"the update server cannot be reached", "le serveur des mises à jour ne répond pas"},
    Entry{"the update server took too long to answer",
          "le serveur des mises à jour a mis trop longtemps à répondre"},
    Entry{"this package has no signing key: updates cannot be verified",
          "ce paquet n'a pas de clé de signature : les mises à jour ne peuvent pas être vérifiées"},
    Entry{"writing the test sequence", "écriture de la séquence de test"},
    Entry{"xdg-mime not found (xdg-utils package): right-click a video > Open with > Kirari and tick "
          "\"always\"",
          "xdg-mime introuvable (paquet xdg-utils) : clic droit sur une vidéo > Ouvrir avec > Kirari, en "
          "cochant « toujours »"},
    Entry{"Kirari is not the default video player: {}", "Kirari n'est pas le lecteur vidéo par défaut : {}"},
    Entry{"{} is available", "{} est disponible"},
};

}  // namespace

std::span<const Entry> french_messages() {
  return kMessages;
}

}  // namespace kirari::app::play::i18n
