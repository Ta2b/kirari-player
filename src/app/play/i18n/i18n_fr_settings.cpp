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
    Entry{"System follows the language of the computer when the player has it, English otherwise. The "
          "change shows at once. Recommended: System.",
          "Système suit la langue de l'ordinateur quand le lecteur l'a, l'anglais sinon. Le changement "
          "se voit tout de suite. Recommandé : Système."},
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
    Entry{"Reduce animations", "Réduire les animations"},
    Entry{"Menus, the bar and the cards appear and go at once, without fading or sliding. Recommended: off, "
          "unless motion on screen bothers you.",
          "Les menus, la barre et les cartes paraissent et s'en vont d'un coup, sans fondu ni glissement. "
          "Recommandé : désactivé, sauf si le mouvement à l'écran vous gêne."},
    Entry{"Accent colour", "Couleur d'accent"},
    Entry{"Colour of the progress bar, of checked boxes and of chosen items. Green, amber and red stay for "
          "recommended choices, warnings and errors. Recommended: Cyan, the colour of the logo.",
          "Couleur de la barre de progression, des cases cochées et des choix faits. Le vert, l'ambre et le "
          "rouge restent au recommandé, aux avertissements et aux erreurs. Recommandé : Cyan, la couleur du "
          "logo."},
    Entry{"Cyan", "Cyan"},
    Entry{"Blue", "Bleu"},
    Entry{"Violet", "Violet"},
    Entry{"Sakura pink", "Rose sakura"},
    Entry{"Interface size", "Taille de l'interface"},
    Entry{"Progress bar", "Barre de lecture"},
    Entry{"Previews on the progress bar", "Aperçus sur la barre de lecture"},
    Entry{
        "Shows a small picture of the video when the mouse is over the progress bar. The picture is the "
        "nearest "
        "keyframe, a few seconds before or at the pointed time. It uses one processor core while "
        "the mouse is over the bar, nothing otherwise. Not for HDR videos. Recommended: off on a laptop, on "
        "otherwise.",
        "Montre une petite image de la vidéo quand la souris survole la barre de lecture. L'image est "
        "l'image "
        "clé la plus proche, au moment visé ou quelques secondes avant. Elle occupe un cœur du processeur "
        "tant que la souris survole la barre, rien sinon. Pas pour les vidéos HDR. Recommandé : "
        "désactivé sur un portable, activé sinon."},
    Entry{"Automatic", "Automatique"},
    Entry{"Autoplay next episode", "Lire l'épisode suivant"},
    Entry{"Offer to skip the opening and ending", "Proposer de passer l'opening et l'ending"},
    Entry{"During an opening or an ending, a button offers to skip it, like Netflix. The player finds them "
          "from the chapters, or else by comparing the episode with its neighbour in the folder, in the "
          "background and without the Internet. Enter presses the button; O skips at any time. Recommended: "
          "on.",
          "Pendant un opening ou un ending, un bouton propose de le passer, comme Netflix. Le lecteur les "
          "trouve par les chapitres, sinon en comparant l'épisode à son voisin du dossier, en fond et sans "
          "Internet. Entrée presse le bouton ; O passe le générique à tout moment. Recommandé : activé."},
    Entry{"Turn on \"Offer to skip the opening and ending\" first.",
          "Activez d'abord « Proposer de passer l'opening et l'ending »."},
    Entry{"Skip automatically", "Passer automatiquement"},
    Entry{
        "Skips the opening and the ending by itself, after the delay below. The button fills up meanwhile, "
        "and Escape cancels. A theme you go back into is not skipped again. Recommended: off.",
        "Passe l'opening et l'ending tout seul, après le délai ci-dessous. Le bouton se remplit pendant ce "
        "temps, et Échap annule. Un générique où l'on revient n'est pas passé une seconde fois. Recommandé : "
        "désactivé."},
    Entry{"Delay before skipping", "Délai avant de passer"},
    Entry{"Seconds of the theme played before it is skipped; 0 skips it as soon as it starts. Paused, the "
          "count waits. Recommended: 3 s.",
          "Les secondes du générique jouées avant qu'il soit passé ; 0 le passe dès son début. En pause, le "
          "compte attend. Recommandé : 3 s."},
    Entry{"Turn on \"Skip automatically\" first.", "Activez d'abord « Passer automatiquement »."},
    Entry{"Online", "En ligne"},
    Entry{"The episodes of this folder advance this series in your lists, from 85% of each episode on.",
          "Les épisodes de ce dossier font avancer cette série dans vos listes, à partir de 85 % de chacun."},
    Entry{"Shows the other seasons and specials AniList knows under this title.",
          "Montre les autres saisons et épisodes spéciaux qu'AniList connaît sous ce titre."},
    Entry{
        "Nothing from this folder goes to your lists, and the card does not ask again. Settings > General > "
        "Online > Change asks again.",
        "Rien de ce dossier ne va dans vos listes, et la carte ne demande plus. Paramètres > Général > En "
        "ligne > Changer redemande."},
    Entry{"Nothing here leaves the computer until you turn it on.",
          "Rien de cet onglet ne sort de l'ordinateur tant que vous ne l'activez pas."},
    Entry{"Openings and endings", "Génériques"},
    Entry{"Discord", "Discord"},
    Entry{"Ask AniSkip", "Demander à AniSkip"},
    Entry{"When chapters and the comparison find nothing, the player asks AniSkip, a shared database of skip "
          "times. The series title read from the file name goes to AniList, then its MyAnimeList number, the "
          "episode number and the video length go to AniSkip; nothing else leaves the computer. Recommended: "
          "off, it uses the Internet.",
          "Quand les chapitres et la comparaison ne trouvent rien, le lecteur demande à AniSkip, une base "
          "partagée de génériques à passer. Le titre de la série, lu dans le nom du fichier, part vers "
          "AniList, puis son numéro MyAnimeList, le numéro de l'épisode et la durée de la vidéo partent vers "
          "AniSkip ; rien d'autre ne sort de l'ordinateur. Recommandé : désactivé, il passe par Internet."},
    Entry{"Ask AnimeThemes", "Demander à AnimeThemes"},
    Entry{
        "When the rest finds nothing, the player downloads the opening and ending music of the series from "
        "AnimeThemes (a few MB each) and finds it in the sound of the episode. Only the series title (to "
        "AniList) and its MyAnimeList number (to AnimeThemes) leave the computer. Recommended: off, it uses "
        "the Internet.",
        "Quand le reste ne trouve rien, le lecteur télécharge la musique de l'opening et de l'ending de la "
        "série depuis AnimeThemes (quelques Mo chacune) et la retrouve dans le son de l'épisode. Seuls le "
        "titre de la série (vers AniList) et son numéro MyAnimeList (vers AnimeThemes) sortent de "
        "l'ordinateur. Recommandé : désactivé, il passe par Internet."},
    Entry{"Show what I watch", "Montrer ce que je regarde"},
    Entry{"Your Discord friends see \"Watching Kirari\", the series and the episode, with the time left. The "
          "series name comes from AniList (the title read from the file name goes there), else from the file "
          "name. The Discord app must run on this computer; it is found again when it starts later. "
          "Recommended: off, your friends see it.",
          "Vos amis Discord voient « Regarde Kirari », la série et l'épisode, avec le temps restant. Le nom "
          "de la série vient d'AniList (le titre lu dans le nom du fichier y part), sinon du nom du fichier. "
          "L'application Discord doit tourner sur cet ordinateur ; elle est retrouvée si elle démarre plus "
          "tard. Recommandé : désactivé, vos amis le voient."},
    Entry{"Anime lists", "Listes d'anime"},
    Entry{"Update my AniList list", "Mettre à jour ma liste AniList"},
    Entry{
        "When you have watched 85% of an episode, its number goes to your AniList list (never backwards: an "
        "episode watched again changes nothing). The series of a folder is asked once, on a small card at "
        "the top left. Recommended: off, it uses the Internet.",
        "Quand 85 % d'un épisode est vu, son numéro part dans votre liste AniList (jamais en arrière : un "
        "épisode revu ne change rien). La série d'un dossier est demandée une fois, sur une petite carte en "
        "haut à gauche. Recommandé : désactivé, il passe par Internet."},
    Entry{"Connect AniList first.", "Connectez d'abord AniList."},
    Entry{"Update my MyAnimeList list", "Mettre à jour ma liste MyAnimeList"},
    Entry{
        "The same for MyAnimeList, with the series found on AniList. Recommended: off, it uses the Internet.",
        "De même pour MyAnimeList, avec la série trouvée sur AniList. Recommandé : désactivé, il passe par "
        "Internet."},
    Entry{"Connect MyAnimeList first.", "Connectez d'abord MyAnimeList."},
    Entry{"Connected as {}.", "Connecté en tant que {}."},
    Entry{"Disconnect", "Déconnecter"},
    Entry{"Checking with the service…", "Vérification auprès du service…"},
    Entry{"AniList shows a long code once you allow Kirari. Copy it and paste it here:",
          "AniList montre un long code une fois Kirari autorisé. Copiez-le et collez-le ici :"},
    Entry{"Code from AniList", "Code d'AniList"},
    Entry{"OK", "OK"},
    Entry{"Allow Kirari in the MyAnimeList page of your browser; it comes back by itself. If the browser "
          "shows an "
          "error page instead, paste its address here:",
          "Autorisez Kirari dans la page MyAnimeList de votre navigateur ; il revient seul. Si le navigateur "
          "montre plutôt une page d'erreur, collez son adresse ici :"},
    Entry{"Address of the page", "Adresse de la page"},
    Entry{"Connect AniList", "Connecter AniList"},
    Entry{"Connect MyAnimeList", "Connecter MyAnimeList"},
    Entry{
        "Opens the page of the service in your browser, where you allow Kirari to update your list. Kirari "
        "keeps the key it gets in its settings folder, readable by your account only; Disconnect forgets it.",
        "Ouvre la page du service dans votre navigateur, où vous autorisez Kirari à mettre à jour votre "
        "liste. Kirari garde la clé obtenue dans son dossier de réglages, lisible de votre seul compte ; "
        "Déconnecter l'oublie."},
    Entry{"Not connected: {}", "Pas connecté : {}"},
    Entry{"This folder: {}.", "Ce dossier : {}."},
    Entry{"This folder is not tracked.", "Ce dossier n'est pas suivi."},
    Entry{"Change", "Changer"},
    Entry{"Forgets the series of this folder: the card asks again.",
          "Oublie la série de ce dossier : la carte la redemande."},
    Entry{"the service refused the key; connect again", "le service a refusé la clé ; reconnectez-vous"},
    Entry{"this is not the code AniList shows", "ce n'est pas le code que montre AniList"},
    Entry{"this address has no answer from MyAnimeList",
          "cette adresse ne porte pas de réponse de MyAnimeList"},
    Entry{"curl was not found on this computer", "curl est introuvable sur cet ordinateur"},
    Entry{"the key could not be saved", "la clé n'a pas pu être gardée"},
    Entry{"the service did not answer (Internet connection?)",
          "le service n'a pas répondu (connexion Internet ?)"},
    Entry{"Screenshots", "Captures d'écran"},
    Entry{"Screenshot folder", "Dossier des captures"},
    Entry{"Where S (with subtitles) and Shift+S (without) save the picture, in SDR PNG that shows right "
          "everywhere, one folder per series. Recommended: the default folder, Kirari in your Pictures.",
          "Où S (avec les sous-titres) et Maj+S (sans) enregistrent l'image, en PNG SDR qui s'affiche juste "
          "partout, un dossier par série. Recommandé : le dossier par défaut, Kirari dans vos Images."},
    Entry{"This video: opening {}.", "Cette vidéo : opening {}."},
    Entry{"This video: ending {}.", "Cette vidéo : ending {}."},
    Entry{"This video: opening {}, ending {}.", "Cette vidéo : opening {}, ending {}."},
    Entry{"Balance", "Équilibre"},
    Entry{"Performance", "Performance"},
    Entry{
        "SPAN in INT8 on cards with fast integer math (GTX 10 and 16, Radeon RX 5000 and 6000 without "
        "matrix units, RDNA 4, RTX 20). A speed option: not measured, the picture may lose fine detail. Only "
        "offered when the INT8 model is installed.",
        "SPAN en INT8 sur les cartes rapides en calcul entier (GTX 10 et 16, Radeon RX 5000 et 6000 sans "
        "unités matricielles, RDNA 4, RTX 20). Une option de vitesse : non mesurée, l'image peut perdre des "
        "détails fins. Proposé seulement quand le modèle INT8 est installé."},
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
    Entry{"Start export", "Exporter"},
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
    Entry{"OLED screen", "Écran OLED"},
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
    Entry{"Pipeline", "Chaîne"},
    Entry{"Playback", "Lecture"},
    Entry{"Preset", "Préréglage"},
    Entry{"Quality", "Qualité"},
    Entry{"Recommended", "Recommandé"},
    Entry{"Run the wizard again", "Relancer l'assistant"},
    Entry{"Report a problem", "Signaler un problème"},
    Entry{"Copy the report and open the page", "Copier le rapport et ouvrir la page"},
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
    Entry{"Lets glows that stand out from their surroundings (magic, lamps, screens) shine above the "
          "surfaces instead of being held at their level. Applies to playback and export. Speed: "
          "negligible cost. Recommended: on.",
          "Laisse les lueurs qui se détachent de leur entourage (magie, lampes, écrans) briller "
          "au-dessus des surfaces au lieu d'être tenues à leur niveau. S'applique à la lecture et à "
          "l'export. Vitesse : coût négligeable. Recommandé : activé."},
    Entry{"the CUDA kernels are checked against Vulkan", "les noyaux CUDA sont vérifiés contre Vulkan"},
    Entry{"the CUDA kernels serve without their check", "les noyaux CUDA servent sans vérification"},
    Entry{"Check the CUDA kernels", "Vérifier les noyaux CUDA"},
    Entry{"The first time a model opens at a given size, its picture is compared with the Vulkan "
          "engine's reference. If our CUDA kernels give a wrong picture on this card, Vulkan takes over. "
          "Recommended: on.",
          "La première fois qu'un modèle s'ouvre à une taille donnée, son image est comparée à la "
          "référence du moteur Vulkan. Si nos noyaux CUDA donnent une image fausse sur cette carte, "
          "Vulkan prend le relais. Recommandé : activé."},
    Entry{"Always use native CUDA", "Toujours utiliser CUDA natif"},
    Entry{
        "RIFE, DistilDRBA and GMFSS already run on our own CUDA kernels. Without this option, "
        "the player still builds the TensorRT plans of these models the first time (a few "
        "minutes per model and size): it compares our kernels against them when loading and "
        "falls back on them if our kernels are refused. With it, the weights go straight "
        "into our kernels: no build, no waiting at first launch, but no TensorRT fallback "
        "either. DistilDRBA needs Balanced precision.",
        "RIFE, DistilDRBA et GMFSS tournent déjà sur nos propres noyaux CUDA. Sans cette option, le lecteur "
        "construit quand même les plans TensorRT de ces modèles la première fois (quelques minutes par "
        "modèle "
        "et par taille) : il s’en sert au chargement pour vérifier nos noyaux, et comme secours si nos "
        "noyaux "
        "sont refusés. Avec elle, les poids vont directement dans nos noyaux : aucune construction, aucune "
        "attente au premier lancement, mais plus de secours TensorRT. DistilDRBA demande le cran Équilibre."},
    Entry{"Surface white", "Blanc des surfaces"},
    Entry{"Saturation", "Saturation"},
    Entry{"Scaler", "Filtre"},
    Entry{"Settings", "Paramètres"},
    Entry{"Size", "Taille"},
    Entry{"Steady frame rate (VRR flicker)", "Cadence fixe (scintillement VRR)"},
    Entry{"Subtitle language", "Langue des sous-titres"},
    Entry{"Delay", "Décalage"},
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
    Entry{"the frame ring grows for this interpolation",
          "l'anneau d'images s'agrandit pour cette interpolation"},
    Entry{"the interpolation engine loads (built the first time for this size)",
          "le moteur d'interpolation est chargé (construit la première fois pour cette taille)"},
    Entry{"the output device changes", "l'appareil de sortie change"},
    Entry{"night mode changes", "le mode nuit change"},
    Entry{"the subtitle style changes", "l'allure des sous-titres change"},
    Entry{"the working resolution changes", "la résolution de travail change"},
    Entry{"warp order follows the output", "l'ordre du warp suit la sortie"},
    Entry{"warp runs after SPAN", "le warp passe après SPAN"},
    Entry{"warp runs before SPAN", "le warp passe avant SPAN"},
    Entry{"whole DistilDRBA instead of fused DistilDRBA",
          "DistilDRBA entier à la place du DistilDRBA fusionné"},
    Entry{"whole RIFE instead of fused RIFE", "RIFE entier à la place du RIFE fusionné"},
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
