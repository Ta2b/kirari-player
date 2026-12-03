// Table française de l'onglet Export, des moteurs, de Général > Application et des mises à jour
// (i18n_fr.h). Chaque entrée : (clé anglaise, français).
#include <array>

#include "app/play/i18n/i18n_fr.h"

namespace kirari::app::play::i18n {
namespace {

constexpr std::array kSystemPages{
    Entry{"A notification when a new version is out; you install it yourself.",
          "Une notification quand une nouvelle version existe ; vous l'installez vous-même."},
    Entry{"Kirari is already the default video player.", "Kirari est déjà le lecteur par défaut des vidéos."},
    Entry{"Download page", "Page de téléchargement"},
    Entry{"The last check failed: {}", "La dernière vérification a échoué : {}"},
    Entry{"AV1 10-bit: smaller at equal quality; needs a GPU AV1 encoder (RTX 40/50, Radeon RX 7000/9000, "
          "Intel Arc).",
          "AV1 10 bits : plus compact à qualité égale ; demande un encodeur AV1 dans le GPU (RTX 40/50, "
          "Radeon RX 7000/9000, Intel Arc)."},
    Entry{
        "Above the playback output, libplacebo scales further (EWA Lanczos): a bigger file, no more detail.",
        "Au-dessus de la sortie de la lecture, libplacebo agrandit encore (EWA Lanczos) : fichier plus "
        "lourd, pas plus de détail."},
    Entry{"Add to \"Open with\"", "Ajouter à « Ouvrir avec »"},
    Entry{"At every launch", "À chaque lancement"},
    Entry{"At every launch, Daily, Weekly", "À chaque lancement, Chaque jour, Chaque semaine"},
    Entry{"At scene cuts and held drawings the previous frame repeats, so the file keeps a constant frame "
          "rate any editor reads.",
          "Aux coupes de scène et dessins tenus, l'image précédente est répétée : le fichier garde une "
          "cadence fixe, lue par tout logiciel de montage."},
    Entry{"At this frame rate MKV rounds frames to the millisecond; .mp4 or .mov keeps exact times but drops "
          "subtitles and fonts.",
          "À cette fréquence, le MKV arrondit les images à la milliseconde ; .mp4 ou .mov garde les instants "
          "exacts, sans sous-titres ni polices."},
    Entry{"Audio, subtitles, fonts and chapters are copied as is. Playback stops during the export; Esc "
          "cancels.",
          "Audio, sous-titres, polices et chapitres sont copiés tels quels. La lecture s'arrête pendant "
          "l'export ; Échap l'annule."},
    Entry{"Available: {}", "Disponible : {}"},
    Entry{"Below the playback output, libplacebo scales down with its best filter (EWA Lanczos).",
          "Sous la sortie de la lecture, libplacebo réduit avec son meilleur filtre (EWA Lanczos)."},
    Entry{"Built engines", "Moteurs construits"},
    Entry{"Cancel##span_prepare", "Annuler##span_prepare"},
    Entry{"Check now", "Vérifier maintenant"},
    Entry{"Choose the output file.", "Choisissez le fichier exporté."},
    Entry{"Codec", "Codec"},
    Entry{"Constant frame rate", "Cadence fixe"},
    Entry{
        "Checks for a new version of Kirari, signed, and tells you; nothing is installed. Recommended: "
        "Daily.",
        "Cherche une nouvelle version de Kirari, signée, et vous prévient ; rien ne s'installe. Recommandé : "
        "Chaque jour."},
    Entry{"Daily", "Chaque jour"},
    Entry{"Automatic (dedicated card first)", "Automatique (la carte dédiée d'abord)"},
    Entry{"Default", "Par défaut"},
    Entry{"Default folder", "Dossier par défaut"},
    Entry{"Default player", "Lecteur par défaut"},
    Entry{"Graphics card", "Carte graphique"},
    Entry{"{} does not open on this GPU: choose the NVIDIA card in Settings > Video > Engines ({} stays "
          "active)",
          "{} ne s'ouvre pas sur ce GPU : choisissez la carte NVIDIA dans Paramètres > Vidéo > Moteurs ({} "
          "reste en "
          "service)"},
    Entry{"Default##moteurs", "Par défaut##moteurs"},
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
    Entry{"Install folder", "Dossier d'installation"},
    Entry{"Install more engines…", "Installer d'autres moteurs…"},
    Entry{"Installed version: {}", "Version installée : {}"},
    Entry{"Last check: {}", "Dernière vérification : {}"},
    Entry{"MP4 and MOV keep exact frame times, chapters and compatible audio, but no subtitles or fonts. Use "
          ".mkv to keep everything. Esc cancels.",
          "MP4 et MOV gardent les instants exacts, les chapitres et l'audio compatible, mais ni sous-titres "
          "ni polices. Utilisez .mkv pour tout garder. Échap annule."},
    Entry{"Make this the default player", "Faire de ce lecteur le lecteur par défaut"},
    Entry{"Never", "Jamais"},
    Entry{"No update notifications. Engine packages of this version are still looked up.",
          "Aucune notification de mise à jour. Les paquets de moteurs de cette version restent consultés."},
    Entry{"No engine built yet.", "Aucun moteur construit."},
    Entry{"Notify me", "Me prévenir"},
    Entry{"Open a video: the export uses its settings and is named next to it.",
          "Ouvrez une vidéo : l'export reprend ses réglages et se nomme à côté d'elle."},
    Entry{"Playback output · {}x{}", "Sortie de la lecture · {}x{}"},
    Entry{"Prepare again for this video", "Refaire la préparation pour cette vidéo"},
    Entry{"Remove from \"Open with\"", "Retirer de « Ouvrir avec »"},
    Entry{"SPAN Performance mode (FP8)", "Mode Performance de SPAN (FP8)"},
    Entry{"Same engines and settings as playback, with no skipped frame.",
          "Mêmes moteurs et réglages qu'à la lecture, sans image sautée."},
    Entry{"HDR anime grade", "Étalonnage HDR anime"},
    Entry{"Grade the export", "Étalonner l'export"},
    Entry{"Dynamic range", "Plage dynamique"},
    Entry{"HDR10", "HDR10"},
    Entry{"The source is already HDR: it is exported as is, without the grade.",
          "La source est déjà HDR : elle est exportée telle quelle, sans étalonnage."},
    Entry{"Without the grade the file keeps the picture of the chain, in the source's colors (SDR).",
          "Sans étalonnage, le fichier garde l'image de la chaîne, aux couleurs de la source (SDR)."},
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
    Entry{"This file exists: it is replaced only when the export succeeds.",
          "Ce fichier existe : il n'est remplacé qu'à la fin d'un export réussi."},
    Entry{"This file is the video being played.", "Ce fichier est la vidéo lue."},
    Entry{"This folder does not exist.", "Ce dossier n'existe pas."},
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
    Entry{"Weekly", "Chaque semaine"},
    Entry{"With SPAN's Performance precision, the player prepares this mode by itself for the open video "
          "(about a minute, FP16 meanwhile). Redo it by hand here.",
          "Avec la précision Performance de SPAN, le lecteur prépare ce mode seul pour la vidéo ouverte "
          "(environ une minute, en FP16 entre-temps). Refaites-le à la main ici."},
    Entry{"Working…", "En cours…"},
    Entry{"Cached", "En cache"},
    Entry{"Loaded", "Chargé"},
};

}  // namespace

std::span<const Entry> french_system() {
  return kSystemPages;
}

}  // namespace kirari::app::play::i18n
