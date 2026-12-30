// French table of the Video > Upscaling and Video > Interpolation tabs (i18n_fr.h): levels, options, status
// notes, VRR, temporal stabilization. Each entry: (English key, French).
#include <array>

#include "app/play/i18n/i18n_fr.h"

namespace kirari::app::play::i18n {
namespace {

constexpr std::array kImageTabs{
    Entry{"Strength", "Niveau"},
    Entry{" (recommended)", " (recommandé)"},
    Entry{"Too slow for playback on this card.", "Trop lent pour la lecture sur cette carte."},
    Entry{"AnimeJaNai is too slow for playback on this card, which has no matrix units; it remains "
          "useful for export.",
          "AnimeJaNai est trop lent pour la lecture sur cette carte, sans unités matricielles ; il reste "
          "utile à l'export."},
    Entry{"GMFSS is too slow for playback on this card, which has no matrix units; it remains useful "
          "for export.",
          "GMFSS est trop lent pour la lecture sur cette carte, sans unités matricielles ; il reste utile "
          "à l'export."},
    Entry{"{} fps", "{} FPS"},
    Entry{"4K output: ×3 and above need a high-end GPU. A 720p working resolution lightens everything.",
          "Sortie 4K : ×3 et plus demandent un GPU haut de gamme. Une résolution de travail de 720p allège "
          "tout."},
    Entry{"Above ×4 a pair that moves fast needs a RIFE pass per created frame; a fast GPU is needed or "
          "frames are "
          "skipped.",
          "Au-delà de ×4, une paire qui bouge vite demande une passe RIFE par image créée : il faut un GPU "
          "rapide, "
          "sinon des images sont sautées."},
    Entry{"Mode", "Mode"},
    Entry{"Max ({} fps)", "Max ({} FPS)"},
    Entry{"Turn off if the graphics card can't keep up", "Couper si la carte graphique ne suit pas"},
    Entry{"Frame pacing", "Cadence"},
    Entry{"Steady", "Stable"},
    Entry{"Highest rate", "Maximale"},
    Entry{
        "Each frame stays on screen for the same number of refreshes: a lower but even rate, for when the "
        "card is far below the display's rate.",
        "Chaque image reste à l'écran le même nombre de rafraîchissements : un débit plus bas mais régulier, "
        "pour une carte loin de la fréquence de l'écran."},
    Entry{"As many frames as the card can render, at slightly uneven intervals. Recommended.",
          "Autant d'images que la carte peut en rendre, à intervalles un peu irréguliers. Recommandé."},
    Entry{"What to show when the card can't render every refresh. No effect with VRR.",
          "Ce qu'on montre quand la carte ne rend pas chaque rafraîchissement. Sans effet avec le VRR."},
    Entry{"If the card can't keep up for about 10 s, interpolation stops for this video and upscaling "
          "keeps running, instead of stuttering. Recommended: on. Auto only.",
          "Si la carte ne suit pas pendant environ 10 s, l'interpolation s'arrête pour cette vidéo et "
          "l'agrandissement continue, au lieu de saccader. Recommandé : activé. Auto seulement."},
    Entry{"The highest frame rate interpolation aims for; a lower limit saves power and heat. Recommended:"
          " the display maximum.",
          "La cadence la plus haute visée par l'interpolation ; une limite plus basse économise l'énergie "
          "et la chauffe. Recommandé : le maximum de l'écran."},
    Entry{"FPS limit", "Limite de FPS"},
    Entry{"Steady pacing rounds this limit to {:.1f} fps (whole refreshes per frame).",
          "La cadence Stable arrondit cette limite à {:.1f} FPS (un nombre entier de rafraîchissements par "
          "image)."},
    Entry{"Here interpolation goes up to ×{} ({:.0f} fps limit).",
          "Ici, l'interpolation va jusqu'à ×{} (limite de {:.0f} FPS)."},
    Entry{"GMFSS could not load for this video. RIFE is running instead.",
          "GMFSS n'a pas pu se charger pour cette vidéo. RIFE est utilisé à la place."},
    Entry{"Variant", "Variante"},
    Entry{"The lighter or finer version of the chosen engine.",
          "La version plus légère ou plus fine du moteur choisi."},
    Entry{"AnimeJaNai only", "AnimeJaNai seulement"},
    Entry{"Recommended.", "Recommandé."},
    Entry{"a model chosen on the command line", "un modèle choisi en ligne de commande"},
    Entry{"only one variant is installed", "une seule variante est installée"},
    Entry{
        "Redraws the video at twice its size: sharper lines and less blur on a big screen. From lightest to "
        "finest; it is the heaviest step, choose a lighter engine or variant first if the video stutters.",
        "Redessine la vidéo au double de sa taille : des traits plus nets et moins de flou sur un grand "
        "écran. Du plus léger au plus fin ; c'est l'étape la plus lourde, choisissez d'abord un moteur ou "
        "une variante plus légère si la vidéo saccade."},
    Entry{"Small networks written as shaders: runs on any graphics card, even integrated. Quality impact: "
          "modest gain over plain scaling.",
          "De petits réseaux écrits en shaders : tourne sur toute carte graphique, même intégrée. Impact "
          "sur la qualité : gain modeste face à un simple agrandissement."},
    Entry{"A light network for small graphics cards and integrated GPUs.",
          "Un réseau léger pour les petites cartes graphiques et les GPU intégrés."},
    Entry{"SPAN trained on anime: the finest lines, for dedicated graphics cards.",
          "SPAN entraîné sur l'anime : les traits les plus fins, pour les cartes graphiques dédiées."},
    Entry{"HQ", "HQ"},
    Entry{"Small networks: the lightest.", "Petits réseaux : le plus léger."},
    Entry{"Larger networks: cleaner lines, about four times the cost.",
          "Réseaux plus grands : des traits plus propres, pour environ quatre fois le coût."},
    Entry{"16 channels: about four times less work, for the weakest integrated GPUs.",
          "16 canaux : environ quatre fois moins de calcul, pour les GPU intégrés les plus faibles."},
    Entry{"32 channels: finer detail.", "32 canaux : des détails plus fins."},
    Entry{"Balanced", "Équilibré"},
    Entry{"Firm, clean lines; keeps up on most dedicated cards.",
          "Des traits fermes et propres ; suit sur la plupart des cartes dédiées."},
    Entry{"Finer detail, for strong graphics cards.",
          "Des détails plus fins, pour les cartes graphiques puissantes."},
    Entry{"Lines", "Traits"},
    Entry{"Standard", "Standard"},
    Entry{"Sharper", "Plus net"},
    Entry{"How AnimeJaNai draws lines.", "La façon dont AnimeJaNai dessine les traits."},
    Entry{"AnimeJaNai as trained: natural lines.", "AnimeJaNai tel qu'entraîné : des traits naturels."},
    Entry{"Crisper lines, a little harsher; a matter of taste.",
          "Des traits plus nets, un peu plus durs ; affaire de goût."},
    Entry{"Greyed out: the video is already HDR, it is shown without the anime grade.",
          "Grisé : la vidéo est déjà en HDR, elle s'affiche sans l'étalonnage anime."},
    Entry{"Greyed out: the anime grade is off, the video keeps its own colors.",
          "Grisé : l'étalonnage anime est désactivé, la vidéo garde ses propres couleurs."},
    Entry{"Anime grade", "Étalonnage anime"},
    Entry{"the anime grade is off", "l'étalonnage anime est désactivé"},
    Entry{
        "Denser colors, deeper blacks and brighter highlights, on an HDR display as on an SDR one: the "
        "\"HDR colours\" of the wizard. Off, the video keeps its own colors. Recommended: on.",
        "Des couleurs plus denses, des noirs plus profonds et des lumières plus vives, sur un écran HDR "
        "comme sur un écran SDR : les « Couleurs HDR » de l'assistant. Désactivé, la vidéo garde ses propres "
        "couleurs. Recommandé : activé."},
    Entry{"Auto", "Auto"},
    Entry{"Frame rate", "Images par seconde"},
    Entry{"HDR when the system is in HDR and the display is bright enough (350 nits). Recommended.",
          "HDR quand le système est en HDR et que l'écran est assez lumineux (350 nits). Recommandé."},
    Entry{"HDR whenever the system is in HDR.", "HDR dès que le système est en HDR."},
    Entry{"SDR, even on an HDR display.", "SDR, même sur un écran HDR."},
    Entry{"The picture sent to the display. HDR needs HDR turned on in the system.",
          "L'image envoyée à l'écran. Le HDR demande le HDR activé dans le système."},
    Entry{"DistilDRBA model not found in {} ({}); RIFE is used instead.",
          "Modèle DistilDRBA introuvable dans {} ({}) ; RIFE prend la place."},
    Entry{"Downscaler", "Réduction"},
    Entry{"Export skips no frame: a moving pair costs one pass per created frame.",
          "L'export ne saute aucune image : une paire qui bouge coûte une passe par image créée."},
    Entry{"Fused DistilDRBA", "DistilDRBA fusionné"},
    Entry{"Fused RIFE", "RIFE fusionné"},
    Entry{"Sharper in-between frames", "Images intermédiaires plus nettes"},
    Entry{"Reuse the middle frame on long pans", "Réutiliser l'image du milieu"},
    Entry{
        "Long pans are made faster by reusing the middle in-between frame for its neighbors. A trial. Speed: "
        "3 "
        "RIFE passes instead of 5 on a long pan at 144 Hz; the playback time saved is not measured. Quality "
        "impact: −0.26 to +0.46 dB on average against computing each frame (40 sequences of a series), no "
        "worse on "
        "long pans than on calm ones. Recommended: off. RIFE with Keep poses only.",
        "Les longs panoramiques vont plus vite en reprenant l'image intermédiaire du milieu pour ses "
        "voisines. Un "
        "essai. Vitesse : 3 passes RIFE au lieu de 5 sur un long panoramique à 144 Hz ; le temps gagné en "
        "lecture "
        "n'est pas mesuré. Impact sur la qualité : −0,26 à +0,46 dB en moyenne contre le calcul de chaque "
        "image "
        "(40 séquences d'une série), pas pire sur les longs panoramiques que sur les calmes. Recommandé : "
        "désactivé. RIFE avec Garder les poses seulement."},
    Entry{
        "Keeps the rhythm of the animation: characters drawn on twos hold their poses while the background "
        "moves. Solid on fine repeating patterns (bars, grids). Lighter than RIFE when the picture moves; on "
        "calm scenes, up to ×5. One frame of delay.",
        "Garde le rythme de l'animation : les personnages dessinés une image sur deux tiennent leur pose "
        "pendant que le décor bouge. Solide sur les motifs fins répétés (barreaux, grilles). Plus léger que "
        "RIFE quand l'image bouge ; sur les scènes calmes, jusqu'à ×5. Une image de retard."},
    Entry{"The lightest RIFE, with fine lines.", "Le RIFE le plus léger, aux traits fins."},
    Entry{"The most precise RIFE, slightly heavier than RIFE 4.22 lite.",
          "Le RIFE le plus précis, un peu plus lourd que RIFE 4.22 lite."},
    Entry{"Adds frames between the video's own frames for smoother motion, as many as the display and the "
          "graphics card allow. From lightest to heaviest; each engine has its strengths, the heaviest is "
          "not best everywhere.",
          "Ajoute des images entre celles de la vidéo pour un mouvement plus fluide, autant que l'écran et "
          "la carte graphique le permettent. Du plus léger au plus lourd ; chaque moteur a ses points forts, "
          "le plus lourd n'est pas le meilleur partout."},
    Entry{"Follows the motion from one frame to the next, with fine lines: the all-rounder.",
          "Suit le mouvement d'une image à l'autre, avec des traits fins : le plus polyvalent."},
    Entry{"The RIFE network that draws the in-between frames.",
          "Le réseau RIFE qui dessine les images intermédiaires."},
    Entry{"no interpolation model found", "aucun modèle d'interpolation trouvé"},
    Entry{"not an anime frame rate", "pas une cadence d'anime"},
    Entry{"GMFSS (pair)", "GMFSS (paire)"},
    Entry{"GMFSS (fusion)", "GMFSS (fusion)"},
    Entry{"Multiplier", "Multiplicateur"},
    Entry{"No interpolation model found: put a RIFE model in the models folder.",
          "Aucun modèle d'interpolation trouvé : placez un modèle RIFE dans le dossier des modèles."},
    Entry{"Reduced to {} first, so the output stays within 4K.",
          "Réduite d'abord à {}, pour que la sortie reste en 4K."},
    Entry{"Off for this video: {:.2f} fps is not an anime frame rate (23.976 to 30).",
          "Coupée pour cette vidéo : {:.2f} FPS n'est pas une cadence d'anime (de 23,976 à 30)."},
    Entry{"DistilDRBA is running: fused engines.", "DistilDRBA tourne : moteurs fusionnés."},
    Entry{"DistilDRBA is running: whole network.", "DistilDRBA tourne : réseau entier."},
    Entry{"Motion variant: one SPAN pass per source frame.",
          "Variante mouvement : une passe de SPAN par image source."},
    Entry{"Not fused: this engine cannot run it fused.",
          "Non fusionné : ce moteur ne sait pas le fusionner."},
    Entry{"Not fused: the fused engines were refused (see the log).",
          "Non fusionné : les moteurs fusionnés ont été refusés (voir le journal)."},
    Entry{"Not fused: the fused engines were refused ({}); details in the log.",
          "Non fusionné : les moteurs fusionnés ont été refusés ({}) ; le détail est au journal."},
    Entry{"RIFE is not fused: the fused engines were refused ({}); details in the log.",
          "RIFE n'est pas fusionné : les moteurs fusionnés ont été refusés ({}) ; le détail est au journal."},
    Entry{"Fused DistilDRBA unavailable ({}): the whole network runs, slower",
          "DistilDRBA fusionné indisponible ({}) : le réseau entier tourne, plus lent"},
    Entry{"Fused RIFE unavailable ({}): the whole network runs, slower",
          "RIFE fusionné indisponible ({}) : le réseau entier tourne, plus lent"},
    Entry{"{} engine: reduced precision on {} layer(s) for speed ({}, {})",
          "Moteur {} : précision réduite sur {} couche(s) pour gagner en vitesse ({}, {})"},
    Entry{"{:.1f} dB against float", "{:.1f} dB contre le calcul en float"},
    Entry{"loss not measured", "perte non mesurée"},
    Entry{"speed {:+.0f} %", "vitesse {:+.0f} %"},
    Entry{"speed gain not measured", "gain de vitesse non mesuré"},
    Entry{"speed {:+.0f} % on the reference card", "vitesse {:+.0f} % sur la carte de référence"},
    Entry{"{} engine: float32 network computed in FP16 for speed (loss and gain not measured)",
          "Moteur {} : réseau float32 calculé en FP16 pour gagner en vitesse (perte et gain non mesurés)"},
    Entry{"On calm scenes, RIFE is lighter above ×5; when the picture moves, DistilDRBA is lighter at any "
          "multiplier.",
          "Sur les scènes calmes, RIFE est plus léger au-delà de ×5 ; quand l'image bouge, DistilDRBA est "
          "plus léger à tous les multiplicateurs."},
    Entry{"RIFE model", "Modèle RIFE"},
    Entry{"Resolution", "Résolution"},
    Entry{"Precision", "Précision"},
    Entry{"Reduced precision where the player finds no visible difference (60 dB or more against the full "
          "computation), full precision elsewhere. The gain depends on the card and the network; the log "
          "gives the loss and the gain of what was reduced. ArtCNN is the exception: its intermediate values "
          "are always in FP16. Recommended.",
          "Précision réduite là où le lecteur ne trouve aucune différence visible (60 dB ou plus contre le "
          "calcul complet), pleine précision ailleurs. Le gain dépend de la carte et du réseau ; le journal "
          "donne la perte et le gain de ce qui a été réduit. ArtCNN fait exception : ses valeurs "
          "intermédiaires sont toujours en FP16. Recommandé."},
    Entry{
        "Full precision everywhere, except for ArtCNN's intermediate values, which stay in FP16: in FP32 it "
        "takes 18.8 ms per 3 × 3 layer at 1080p (RTX 4070 Ti) and cannot follow the video. Only if you see "
        "banding or artifacts.",
        "Pleine précision partout, sauf pour les valeurs intermédiaires d'ArtCNN, qui restent en FP16 : en "
        "FP32, il prend 18,8 ms par couche 3 × 3 en 1080p (RTX 4070 Ti) et ne suit pas la vidéo. Seulement "
        "si vous voyez des aplats en escalier ou des défauts."},
    Entry{"How precisely the Vulkan engine computes the networks.",
          "La précision avec laquelle le moteur Vulkan calcule les réseaux."},
    Entry{"Source (no downscale)", "Source (sans réduction)"},
    Entry{"Source, no downscale ({})", "Source, sans réduction ({})"},
    Entry{"Fixed ({})", "Fixe ({})"},
    Entry{"Auto renders each frame for the moment it is shown and repeats the previous one when the graphics "
          "card falls behind. Recommended: Auto.",
          "Auto calcule chaque image pour l'instant où elle sera vue et répète la précédente quand la carte "
          "prend du retard. Recommandé : Auto."},
    Entry{"VRR is off in the system: turn on adaptive sync (KDE: Display > Adaptive sync).",
          "VRR coupé par le système : activez la synchronisation adaptative (KDE : Affichage > "
          "Synchronisation adaptative)."},
    Entry{"VRR is off for this window: turn on G-SYNC for windowed and full screen mode (NVIDIA Control "
          "Panel) or FreeSync (AMD Software: Adrenalin).",
          "VRR coupé pour cette fenêtre : activez G-SYNC en mode fenêtré et plein écran (Panneau de "
          "configuration NVIDIA) ou FreeSync (AMD Software : Adrenalin)."},
    Entry{"VRR only works in full screen here: motion may judder in a window.",
          "Ici, le VRR ne marche qu'en plein écran : le mouvement peut saccader en fenêtre."},
    Entry{"VRR is turned off by the system: motion may judder.",
          "VRR coupé par le système : le mouvement peut saccader."},
    Entry{"VRR unavailable: turn on G-Sync / FreeSync / Adaptive Sync to avoid judder.",
          "VRR indisponible : activez G-Sync / FreeSync / Adaptive Sync pour éviter les saccades."},
    Entry{"Without VRR, motion may judder at a fixed refresh rate.",
          "Sans VRR, le mouvement peut saccader à fréquence fixe."},
    Entry{"Off##stabilization", "Désactivée##stabilization"},
    Entry{"Off##interpolation", "Désactivée##interpolation"},
    Entry{"Off##sharpness", "Désactivée##sharpness"},
    Entry{"Light", "Légère"},
    Entry{"Normal##stabilization", "Normale##stabilization"},
    Entry{"Strong", "Forte"},
    Entry{"As encoded", "Comme encodé"},
    Entry{"Stability", "Stabilité"},
    Entry{"Finishing", "Finition"},
    Entry{"Temporal stabilization", "Stabilisation temporelle"},
    Entry{
        "Removes the shimmer from one frame to the next (fizzling lines, crawling textures, flickering "
        "grain) by "
        "comparing each frame with the three before and the three after. Upscaling and interpolation then "
        "work on "
        "a steady picture. Stronger also smooths very small movements, and Strong softens some lines: choose "
        "Normal if the drawing looks blurry in places. Speed at half size, which keeps the "
        "full "
        "detail, at 1080p on an RTX 4070 Ti: the whole stage takes about 12.6 ms per frame in playback with "
        "Vulkan "
        "(not measured with CUDA), of which the network alone 2.1 ms (1.7 ms with CUDA). In Auto, the "
        "calibrated "
        "profile stays followed; after turning it on or off, or changing its size, the Calibration box in "
        "Video > "
        "General says so, and Calibrate now measures again. Recommended: Normal with CUDA (an RTX card), "
        "otherwise "
        "Off.",
        "Retire le fourmillement d'une image à l'autre (traits qui grésillent, textures qui grouillent, "
        "grain qui "
        "scintille) en comparant chaque image aux trois d'avant et aux trois d'après. L'agrandissement et "
        "l'interpolation travaillent ensuite sur une image stable. Plus fort lisse aussi les tout petits "
        "mouvements, et Forte adoucit certains traits : choisissez Normal si le dessin paraît flou par "
        "endroits. Vitesse à demi-taille, qui garde tout le détail, en 1080p sur une RTX 4070 Ti : l'étage "
        "entier prend environ 12,6 ms par image en lecture avec Vulkan (non mesuré avec CUDA), dont 2,1 ms "
        "pour le "
        "réseau seul (1,7 ms avec CUDA). En Auto, le profil calibré reste suivi ; après l'avoir activée, "
        "coupée ou "
        "changé sa taille, l'encadré Calibration de Vidéo > Général le signale, et Calibrer maintenant "
        "mesure à "
        "nouveau. Recommandé : Normale avec CUDA (une carte RTX), sinon Désactivée."},
    Entry{"Stabilization size", "Taille de la stabilisation"},
    Entry{"Half size", "Demi-taille"},
    Entry{"Full size", "Pleine taille"},
    Entry{"The size at which the stabilization works.", "La taille où travaille la stabilisation."},
    Entry{"Works at half size and keeps the full detail. Recommended.",
          "Travaille à demi-taille et garde tout le détail. Recommandé."},
    Entry{
        "Also steadies the finest grain and lines, for about four times the network's cost: the network "
        "alone "
        "takes about 6.2 ms per frame with CUDA and 7.3 ms with Vulkan at 1080p (RTX 4070 Ti); the whole "
        "stage at "
        "this size is not measured. For a card with time to spare.",
        "Stabilise aussi le grain et les traits les plus fins, pour environ quatre fois le coût du réseau : "
        "le "
        "réseau seul prend environ 6,2 ms par image avec CUDA et 7,3 ms avec Vulkan en 1080p (RTX 4070 Ti) ; "
        "l'étage entier à cette taille n'est pas mesuré. Pour une carte qui a du temps de reste."},
    Entry{"temporal stabilization turns off", "la stabilisation temporelle s'arrête"},
    Entry{"temporal stabilization loads (prepared the first time for this size)",
          "la stabilisation temporelle se charge (préparée la première fois pour cette taille)"},
    Entry{"temporal stabilization changes size (prepared the first time for this size)",
          "la stabilisation temporelle change de taille (préparée la première fois pour cette taille)"},
    Entry{"Working resolution", "Résolution de travail"},
    Entry{"the upscaler changes to Anime4K", "l'agrandissement passe à Anime4K"},
};

}  // namespace

std::span<const Entry> french_image() {
  return kImageTabs;
}

}  // namespace kirari::app::play::i18n
