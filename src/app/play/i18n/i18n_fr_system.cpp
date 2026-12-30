// French table of the Export tab, the engines, General > Application and the updates (i18n_fr.h). Each entry:
// (English key, French).
#include <array>

#include "app/play/i18n/i18n_fr.h"

namespace kirari::app::play::i18n {
namespace {

constexpr std::array kSystemPages{
    Entry{"The theme's", "Celui du thème"},
    Entry{"Theme", "Thème"},
    Entry{"Look of the home screen, of the playback bar and of the menus. Classic is Kirari's own. The "
          "others follow "
          "Windows 11 (Fluent), Android and YouTube (Material), mpv's uosc (Minimal), GNOME (Adwaita), a "
          "television "
          "(Living room), Apple before and after its glass (macOS, Liquid Glass) and KDE Plasma (Breeze). "
          "Liquid Glass "
          "bends and blurs the video behind it at each frame: it asks a little more of the graphics card. "
          "The change "
          "shows at once.",
          "Aspect de l'accueil, de la barre de lecture et des menus. Classique est celui de Kirari. Les "
          "autres suivent "
          "Windows 11 (Fluent), Android et YouTube (Material), l'uosc de mpv (Minimal), GNOME (Adwaita), une "
          "télévision (Salon), Apple avant et après son verre (macOS, Liquid Glass) et KDE Plasma (Breeze). "
          "Liquid "
          "Glass déforme et floute la vidéo derrière lui à chaque image : il demande un peu plus à la carte "
          "graphique. "
          "Le changement se voit tout de suite."},
    Entry{"Classic", "Classique"},
    Entry{"Minimal", "Minimal"},
    Entry{"Living room", "Salon"},
    Entry{"Point at a setting to read what it does.", "Pointez un réglage pour lire ce qu'il fait."},
    Entry{"Close", "Fermer"},
    Entry{"The last update attempt failed: {}", "La dernière tentative de mise à jour a échoué : {}"},
    Entry{"Install##update", "Installer##update"},
    Entry{"Ask##update", "Demander##update"},
    Entry{"Skip this version", "Ignorer cette version"},
    Entry{"Remind me later", "Me le rappeler plus tard"},
    Entry{
        "This version of Kirari stays. Settings > General > Application can try again, or the download page "
        "has the new version.",
        "Cette version de Kirari reste. Paramètres > Général > Application permet de réessayer, ou la page "
        "de téléchargement propose la nouvelle version."},
    Entry{"Kirari checks for a new version in the background. At the next launch, it downloads and installs "
          "it with its progress on screen, then restarts on it. If it does not start properly, the previous "
          "version comes back.",
          "Kirari cherche une nouvelle version en arrière-plan. Au lancement suivant, il la télécharge et "
          "l'installe en affichant sa progression, puis redémarre dessus. Si elle ne démarre pas "
          "correctement, la version précédente revient."},
    Entry{"No check, no notification.", "Aucune vérification, aucune notification."},
    Entry{"How often Kirari asks for a new version, at launch. A version found during the session is only "
          "announced. Recommended: at every launch.",
          "À quelle fréquence Kirari cherche une nouvelle version, au lancement. Une version trouvée pendant "
          "la session est seulement annoncée. Recommandé : à chaque lancement."},
    Entry{"Kirari never looks for a new version", "Kirari ne cherche jamais de nouvelle version"},
    Entry{"Install now", "Installer maintenant"},
    Entry{"Kirari {} is downloaded: Restart to install puts it in place",
          "Kirari {} est téléchargé : Redémarrer pour installer le met en place"},
    Entry{"Kirari {} is ready: Settings > General > Application > Restart to install",
          "Kirari {} est prêt : Paramètres > Général > Application > Redémarrer pour installer"},
    Entry{"New version", "Nouvelle version"},
    Entry{"Kirari checks for a new version and verifies its signature before installing it. Nothing is "
          "downloaded or installed without it being shown. Recommended: Ask.",
          "Kirari cherche une nouvelle version et vérifie sa signature avant de l'installer. Rien n'est "
          "téléchargé ni installé sans que ce soit affiché. Recommandé : Demander."},
    Entry{"Available: {} (skipped)", "Disponible : {} (version ignorée)"},
    Entry{"Kirari checks for a new version in the background, then offers it on a screen at the next "
          "launch: Install now, Skip this version or Remind me later.",
          "Kirari cherche une nouvelle version en arrière-plan, puis la propose sur un écran au lancement "
          "suivant : Installer maintenant, Ignorer cette version ou Me le rappeler plus tard."},
    Entry{"Kirari {} is downloaded. Click Restart to install.",
          "Kirari {} est téléchargé. Cliquez sur Redémarrer pour installer."},
    Entry{
        "This copy of Kirari is installed by your system, or in a folder Kirari cannot write to: the player "
        "only announces new versions.",
        "Cette copie de Kirari est installée par votre système, ou dans un dossier où Kirari ne peut pas "
        "écrire : le lecteur annonce seulement les nouvelles versions."},
    Entry{"Kirari will restart to install it.", "Kirari va redémarrer pour l'installer."},
    // The update screen at launch (update_screen.cpp).
    Entry{"Kirari update", "Mise à jour de Kirari"},
    Entry{"Kirari {} is available", "Kirari {} est disponible"},
    Entry{
        "Kirari downloads it, checks its signature, then restarts on it. If it does not start properly, the "
        "previous version comes back.",
        "Kirari la télécharge, vérifie sa signature, puis redémarre dessus. Si elle ne démarre pas "
        "correctement, la version précédente revient."},
    Entry{"What's new", "Nouveautés"},
    Entry{"To install updates without being asked, or to stop checking: Settings > General > Application.",
          "Pour installer les mises à jour sans qu'on vous le demande, ou ne plus vérifier : Paramètres > "
          "Général > "
          "Application."},
    Entry{"Installing Kirari {}", "Installation de Kirari {}"},
    Entry{"Downloading: {} of {} MB", "Téléchargement : {} sur {} Mo"},
    Entry{"Checking and preparing the new version", "Vérification et préparation de la nouvelle version"},
    Entry{"Kirari {} could not be installed", "Kirari {} n'a pas pu être installé"},
    Entry{"Kirari {} is ready", "Kirari {} est prêt"},
    Entry{"Check for updates", "Recherche de mises à jour"},
    Entry{"Check every", "Vérifier chaque"},
    Entry{"Versions offered", "Versions proposées"},
    Entry{"Stable##channel", "Stables##channel"},
    Entry{"Test##channel", "Test##channel"},
    Entry{"The finished versions only.", "Seulement les versions terminées."},
    Entry{"The test versions (rc) too, published more often and before they are finished: they may have more "
          "defects.",
          "Aussi les versions de test (rc), publiées plus souvent et avant d'être terminées : elles peuvent "
          "avoir plus de défauts."},
    Entry{"The versions Kirari looks for. Back on Stable, the test version installed stays until a newer "
          "stable one comes out. Recommended: Stable.",
          "Les versions que Kirari cherche. De retour sur Stables, la version de test installée reste "
          "jusqu'à la sortie d'une version stable plus récente. Recommandé : Stables."},
    Entry{"The update is downloading", "La mise à jour se télécharge"},
    Entry{"cannot read", "lecture impossible"},
    Entry{"cannot replace", "remplacement impossible"},
    Entry{"cannot write", "écriture impossible"},
    Entry{"cannot restore", "restauration impossible"},
    Entry{"Restart to install", "Redémarrer pour installer"},
    Entry{"Downloading Kirari {}: {} of {} MB", "Téléchargement de Kirari {} : {} sur {} Mo"},
    Entry{"Kirari {}: the download is tried again later",
          "Kirari {} : le téléchargement sera retenté plus tard"},
    Entry{"Kirari {} did not start on this computer: the player waits for the next version",
          "Kirari {} n'a pas démarré sur cet ordinateur : le lecteur attend la version suivante"},
    Entry{"Kirari {} does not start on this computer", "Kirari {} ne démarre pas sur cet ordinateur"},
    Entry{"the release changed during the download", "la version publiée a changé pendant le téléchargement"},
    Entry{"Kirari {} stopped before playing a video {} times: the previous version is back until the next "
          "one",
          "Kirari {} s'est arrêté {} fois avant de lire une vidéo : la version précédente revient jusqu'à la "
          "suivante"},
    Entry{
        "Some files of the previous version of Kirari could not be put back. Close the other programs, then "
        "open Kirari again; if this persists, install Kirari again.",
        "Certains fichiers de la version précédente de Kirari n'ont pas pu être remis. Fermez les autres "
        "programmes, puis rouvrez Kirari ; si cela continue, réinstallez Kirari."},
    Entry{"Kirari is still installing an update. Open it again in a moment.",
          "Kirari installe encore une mise à jour. Rouvrez-le dans un instant."},
    Entry{
        "Kirari {} played no video in {} launches: the previous version is back until the next one",
        "Kirari {} n'a lu aucune vidéo en {} lancements : la version précédente revient jusqu'à la suivante"},
    Entry{"Kirari {} is installed", "Kirari {} est installé"},
    Entry{"the installation of Kirari {} was interrupted: the previous version is back",
          "l'installation de Kirari {} a été interrompue : la version précédente est revenue"},
    Entry{"cannot unpack the update", "impossible de décompresser la mise à jour"},
    Entry{"tar not found: cannot unpack the update",
          "tar introuvable : impossible de décompresser la mise à jour"},
    Entry{"the downloaded update does not have the expected size",
          "la mise à jour téléchargée n'a pas la taille attendue"},
    Entry{"the downloaded update does not match the signed manifest",
          "la mise à jour téléchargée ne correspond pas au manifeste signé"},
    Entry{"the new version has no file for this copy of the player",
          "la nouvelle version n'a pas de fichier pour cette copie du lecteur"},
    Entry{"the prepared update is missing", "la mise à jour préparée a disparu"},
    Entry{"the update archive does not hold the player",
          "l'archive de mise à jour ne contient pas le lecteur"},
    Entry{"the update file has an unexpected name", "le fichier de mise à jour a un nom inattendu"},
    Entry{"the update file has an unexpected size", "le fichier de mise à jour a une taille inattendue"},
    Entry{"the update file is outside the releases repository",
          "le fichier de mise à jour est hors du dépôt des versions"},
    Entry{"this copy of the player cannot update itself",
          "cette copie du lecteur ne peut pas se mettre à jour"},
    Entry{"Kirari is already the default video player.", "Kirari est déjà le lecteur par défaut des vidéos."},
    Entry{"Download page", "Page de téléchargement"},
    Entry{"AV1 10-bit: smaller at equal quality; encoded by the GPU (RTX 40/50, Radeon RX 7000/9000, Intel "
          "Arc), otherwise by the CPU, more slowly.",
          "AV1 10 bits : plus compact à qualité égale ; encodé par le GPU (RTX 40/50, Radeon RX 7000/9000, "
          "Intel Arc), sinon par le processeur, plus lentement."},
    Entry{
        "Above the playback output, libplacebo scales further (EWA Lanczos): a bigger file, no more detail.",
        "Au-dessus de la sortie de la lecture, libplacebo agrandit encore (EWA Lanczos) : fichier plus "
        "lourd, pas plus de détail."},
    Entry{"Add to \"Open with\"", "Ajouter à « Ouvrir avec »"},
    Entry{"Launch##check", "Lancement##check"},
    Entry{"At scene cuts and held drawings the previous frame repeats, so the file keeps a constant frame "
          "rate any editor reads.",
          "Aux coupes de scène et dessins tenus, l'image précédente est répétée : le fichier garde une "
          "cadence fixe, lue par tout logiciel de montage."},
    Entry{"At this frame rate MKV rounds frames to the millisecond; .mp4 or .mov keeps exact times but drops "
          "subtitles and fonts.",
          "À cette fréquence, le MKV arrondit les images à la milliseconde ; .mp4 ou .mov garde les instants "
          "exacts, sans sous-titres ni polices."},
    Entry{
        "Audio, subtitles, fonts and chapters are copied without loss. Playback stops during the export; Esc "
        "cancels.",
        "Audio, sous-titres, polices et chapitres sont copiés sans perte. La lecture s'arrête pendant "
        "l'export ; Échap l'annule."},
    Entry{"Tracks of the video the file will not contain: {}",
          "Pistes de la vidéo que le fichier ne contiendra pas : {}"},
    Entry{"Available: {}", "Disponible : {}"},
    Entry{"Below the playback output, libplacebo scales down with its best filter (EWA Lanczos).",
          "Sous la sortie de la lecture, libplacebo réduit avec son meilleur filtre (EWA Lanczos)."},
    Entry{"Check now", "Vérifier maintenant"},
    Entry{"Choose the output file.", "Choisissez le fichier exporté."},
    Entry{"Codec", "Codec"},
    Entry{"Constant frame rate", "Cadence fixe"},
    Entry{"Day##check", "Jour##check"},
    Entry{"Automatic (dedicated card first)", "Automatique (la carte dédiée d'abord)"},
    Entry{"Default", "Par défaut"},
    Entry{"Default folder", "Dossier par défaut"},
    Entry{"Default player", "Lecteur par défaut"},
    Entry{"Graphics card", "Carte graphique"},
    Entry{"{} does not open on this GPU: choose the NVIDIA card in Settings > Video > General ({} stays "
          "active)",
          "{} ne s'ouvre pas sur ce GPU : choisissez la carte NVIDIA dans Paramètres > Vidéo > Général ({} "
          "reste en "
          "service)"},
    Entry{"Encoding", "Encodage"},
    Entry{"FFV1 does not fit in a MOV: use .mkv or .mp4.",
          "FFV1 ne va pas dans un MOV : choisissez .mkv ou .mp4."},
    Entry{
        "FFV1 lossless, 4:2:0 10-bit, encoded by the CPU: very large files, for editing.",
        "FFV1 sans perte, 4:2:0 10 bits, encodé par le processeur : fichiers très lourds, pour le montage."},
    Entry{"File", "Fichier"},
    Entry{"Frames the chain does not interpolate are left out: variable frame rate, a bit smaller, fine in "
          "players.",
          "Les images non interpolées sont omises : cadence variable, un peu plus léger, sans souci dans les "
          "lecteurs."},
    Entry{"H.264 8-bit: for older players; gradients are coarser.",
          "H.264 8 bits : pour les anciens lecteurs ; les dégradés y sont moins fins."},
    Entry{"HEVC 10-bit: plays almost everywhere, encoded by the GPU.",
          "HEVC 10 bits : lu presque partout, encodé par le GPU."},
    Entry{"Installed version: {}", "Version installée : {}"},
    Entry{"Last check: {}", "Dernière vérification : {}"},
    Entry{"MP4 and MOV keep exact frame times, chapters and compatible audio, but no subtitles or fonts. Use "
          ".mkv to keep everything. Esc cancels.",
          "MP4 et MOV gardent les instants exacts, les chapitres et l'audio compatible, mais ni sous-titres "
          "ni polices. Utilisez .mkv pour tout garder. Échap annule."},
    Entry{"Make this the default player", "Faire de ce lecteur le lecteur par défaut"},
    Entry{"Never", "Jamais"},
    Entry{"Open a video: the export uses its settings and is named next to it.",
          "Ouvrez une vidéo : l'export reprend ses réglages et se nomme à côté d'elle."},
    Entry{"Playback output · {}x{}", "Sortie de la lecture · {}x{}"},
    Entry{"Remove from \"Open with\"", "Retirer de « Ouvrir avec »"},
    Entry{"Same engines and settings as playback, with no skipped frame.",
          "Mêmes moteurs et réglages qu'à la lecture, sans image sautée."},
    Entry{"The export's own settings below differ from playback's.",
          "Les réglages propres à l'export, ci-dessous, diffèrent de ceux de la lecture."},
    Entry{"Shift the subtitles as in playback ({} ms)", "Décaler les sous-titres comme à la lecture ({} ms)"},
    Entry{"Only the subtitle track chosen in playback is shifted.",
          "Seule la piste de sous-titres choisie à la lecture est décalée."},
    Entry{"Shift the audio by the playback delay ({} ms)", "Décaler l'audio du retard de la lecture ({} ms)"},
    Entry{
        "This delay compensates your current speakers or headphones: other devices play the file out of "
        "sync if it is applied.",
        "Ce retard compense vos enceintes ou votre casque actuels : appliqué, le fichier sera désynchronisé "
        "sur les autres appareils."},
    Entry{"The export grades the interpolated frames themselves, playback grades before interpolating: "
          "highlights on interpolated frames can differ slightly (not measured).",
          "L'export étalonne les images interpolées elles-mêmes, la lecture étalonne avant d'interpoler : "
          "les hautes lumières des images interpolées peuvent légèrement différer (non mesuré)."},
    Entry{"HDR anime grade", "Étalonnage HDR anime"},
    Entry{"Grade the export", "Étalonner l'export"},
    Entry{"Dynamic range", "Plage dynamique"},
    Entry{"HDR10", "HDR10"},
    Entry{"The source is already HDR: it is exported as is, without the grade.",
          "La source est déjà HDR : elle est exportée telle quelle, sans étalonnage."},
    Entry{"Without the grade the file keeps the picture of the chain, in the source's colors (SDR).",
          "Sans étalonnage, le fichier garde l'image de la chaîne, aux couleurs de la source (SDR)."},
    Entry{"H.264 has 8 bits, too few for HDR: gradients will show banding. HEVC and AV1 keep 10.",
          "H.264 n'a que 8 bits, trop peu pour du HDR : les dégradés montreront des paliers. HEVC et AV1 en "
          "gardent 10."},
    Entry{"H.264 has 8 bits, too few for HDR10 without banding: the graded file comes out in SDR.",
          "H.264 n'a que 8 bits, trop peu pour du HDR10 sans paliers : le fichier étalonné sort en SDR."},
    Entry{"Graded SDR (BT.709), like playback on an SDR screen: plays everywhere.",
          "SDR étalonné (BT.709), comme la lecture sur un écran SDR : se lit partout."},
    Entry{"HDR10 (PQ, BT.2020, 1000 nits): needs an HDR screen; SDR screens show it dim or washed out.",
          "HDR10 (PQ, BT.2020, 1000 nits) : demande un écran HDR ; un écran SDR le montre terne ou délavé."},
    Entry{"Source · {}x{}", "Source · {}x{}"},
    Entry{"Suggested name", "Nom proposé"},
    Entry{"The output is an MKV, MP4 or MOV: its name ends in .mkv, .mp4 or .mov.",
          "Le fichier exporté est un MKV, un MP4 ou un MOV : son nom finit par .mkv, .mp4 ou .mov."},
    Entry{"The flash limiter does not apply to the file: its flashes stay as in the source.",
          "Le limiteur de flashs ne s'applique pas au fichier : ses flashs restent ceux de la source."},
    Entry{"This file exists: it is replaced only when the export succeeds.",
          "Ce fichier existe : il n'est remplacé qu'à la fin d'un export réussi."},
    Entry{"This file is the video being played.", "Ce fichier est la vidéo lue."},
    Entry{"This folder does not exist.", "Ce dossier n'existe pas."},
    Entry{"This drive is FAT32: a file there stops at 4 GiB, too small for an export. Choose a folder on an "
          "NTFS, exFAT or ext4 drive.",
          "Ce disque est en FAT32 : un fichier s'y arrête à 4 Gio, trop peu pour un export. Choisissez un "
          "dossier sur un disque NTFS, exFAT ou ext4."},
    Entry{"This is a file, not a folder.", "C'est un fichier, pas un dossier."},
    Entry{"Waiting for the file: reading it takes longer than usual",
          "En attente du fichier : sa lecture prend plus de temps que d'habitude"},
    Entry{"Waiting for the folder…", "En attente du dossier…"},
    Entry{"This folder cannot be written to.", "Ce dossier n'accepte pas l'écriture."},
    Entry{"Give a full path (starting at the root of a drive).",
          "Donnez un chemin complet (depuis la racine d'un disque)."},
    Entry{"This package has no signing key: updates cannot be verified.",
          "Ce paquet n'a pas de clé de signature : les mises à jour ne peuvent pas être vérifiées."},
    Entry{"Updates", "Mises à jour"},
    Entry{"Use the playback settings", "Reprendre les réglages de la lecture"},
    Entry{"Very high aims for a picture identical to playback; High and Standard make smaller files.",
          "Très haute vise une image identique à la lecture ; Haute et Standard donnent des fichiers plus "
          "légers."},
    Entry{"Videos (mkv, mp4, webm, avi, mov…) open in Kirari from the file manager.",
          "Les vidéos (mkv, mp4, webm, avi, mov…) s'ouvrent dans Kirari depuis le gestionnaire de fichiers."},
    Entry{"{}: the service refused this series, the list is not updated",
          "{} : le service refuse cette série, la liste n'est pas mise à jour"},
    Entry{"Back to Kirari. You can close this tab.", "Retour à Kirari. Vous pouvez fermer cet onglet."},
    Entry{"Week##check", "Semaine##check"},
    Entry{"Working…", "En cours…"},
    // The playback bars and the menu of the picture enhancements.
    Entry{"Picture enhancements", "Améliorations de l'image"},
    Entry{"Stabilization", "Stabilisation"},
    Entry{"SERIES", "SÉRIE"},
    // The home pages.
    Entry{"Earlier", "Plus tôt"},
    Entry{"Sound and text", "Son et texte"},
    Entry{"Home", "Accueil"},
    Entry{"Resume", "Reprendre"},
    Entry{"Start over", "Depuis le début"},
    Entry{"Places", "Emplacements"},
    Entry{"All videos", "Toutes les vidéos"},
    Entry{"Watch videos", "Regarder des vidéos"},
    Entry{"Previous page", "Page précédente"},
    Entry{"Next page", "Page suivante"},
    Entry{"Drag and drop videos here", "Glissez vos vidéos ici"},
    Entry{"Open a video, or drop a file on this window.",
          "Ouvrez une vidéo, ou glissez un fichier sur cette fenêtre."},
    Entry{"You can also drop a file on this window.",
          "Vous pouvez aussi glisser un fichier sur cette fenêtre."},
    Entry{"Drop a file on this window to open it.", "Glissez un fichier sur cette fenêtre pour l'ouvrir."},
};

}  // namespace

std::span<const Entry> french_system() {
  return kSystemPages;
}

}  // namespace kirari::app::play::i18n
