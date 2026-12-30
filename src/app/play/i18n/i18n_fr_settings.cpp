// French table of the settings pages (i18n_fr.h): labels of the tabs and boxes, export codecs, calibration.
// Each entry: (English key, French).
#include <array>

#include "app/play/i18n/i18n_fr.h"

namespace kirari::app::play::i18n {
namespace {

// to_array, not std::array's deduction: clang folds that one and stops at 256 entries.
constexpr auto kSettingsPages = std::to_array<Entry>({
    Entry{" · RIFE (auto Instant)", " · RIFE (auto Instantané)"},
    Entry{" · no interpolation", " · sans interpolation"},
    Entry{" · Quality models", " · modèles de Qualité"},
    Entry{"Display peak", "Pic de l'écran"},
    Entry{"SPAN off", "SPAN coupé"},
    Entry{"Apply", "Appliquer"},
    Entry{"System", "Système"},
    Entry{"The language of this computer: {}.", "La langue de cet ordinateur : {}."},
    Entry{"System follows the language of the computer when the player has it, English otherwise. The "
          "change shows at once. Recommended: System.",
          "Système suit la langue de l'ordinateur quand le lecteur l'a, l'anglais sinon. Le changement "
          "se voit tout de suite. Recommandé : Système."},
    Entry{"Very high##quality", "Très haute##quality"},
    Entry{"High##quality", "Haute##quality"},
    Entry{"this codec loses nothing", "ce codec ne perd rien"},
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
    Entry{"The next heavier setting could not run in full in this test.",
          "Le réglage juste au-dessus n'a pas pu tourner en entier à ce banc."},
    Entry{"The next heavier setting showed its frames too late in this test.",
          "Le réglage juste au-dessus affichait ses images trop tard à ce banc."},
    Entry{"The next heavier setting reached {:.1f} of {:.0f} frames per second in this test.",
          "Le réglage juste au-dessus atteignait {:.1f} images par seconde sur {:.0f} visées à ce banc."},
    Entry{"lighter models (SPAN Performance, RIFE 4.22 lite)",
          "modèles plus légers (SPAN Performance, RIFE 4.22 lite)"},
    Entry{"lighter SPAN model (Performance)", "modèle SPAN plus léger (Performance)"},
    Entry{"ArtCNN C4F16 instead of SPAN (no matrix units)",
          "ArtCNN C4F16 au lieu de SPAN (pas d'unités matricielles)"},
    Entry{"FP16 · f32 sums", "FP16 · sommes f32"},
    Entry{"lighter interpolation model (RIFE 4.22 lite)",
          "modèle d'interpolation plus léger (RIFE 4.22 lite)"},
    Entry{"nothing to measure: upscaling and interpolation are both off",
          "rien à mesurer : l'agrandissement et l'interpolation sont tous deux coupés"},
    Entry{"Interpolation runs in Auto mode. The working resolution goes up to the 1080p of the test "
          "sequence; SPAN doubles it.",
          "L'interpolation tourne en mode Auto. La résolution de travail monte jusqu'à 1080p, la "
          "hauteur de la séquence d'essai ; SPAN la double."},
    Entry{"SPAN: {} in FP16 · RIFE: {}", "SPAN : {} en FP16 · RIFE : {}"},
    Entry{"holds", "tient"},
    Entry{"unknown", "inconnu"},
    Entry{"Downscale", "Réduction"},
    Entry{"Upscale", "Agrandissement"},
    Entry{"1% low", "1 % bas"},
    Entry{"{:.1f} % lost", "{:.1f} % d'images perdues"},
    Entry{"Green: recommended, with margin. Orange: holds just barely, or misses a little. Red: this "
          "machine cannot keep up.",
          "Vert : recommandé, avec de la marge. Orange : tient de justesse, ou rate de peu. Rouge : la "
          "machine ne suit pas."},
    Entry{"Incomplete: could not run in full on this PC ({}).",
          "Incomplet : n'a pas pu tourner en entier sur ce PC ({})."},
    Entry{" ; playback resumes at the same spot", " ; la lecture reprend au même endroit"},
    Entry{"All statistics", "Toutes les statistiques"},
    Entry{"All statistics ({})", "Toutes les statistiques ({})"},
    Entry{"Application", "Application"},
    Entry{"Audio language", "Langue audio"},
    Entry{"Reduce animations", "Réduire les animations"},
    Entry{"Menus, the bar and the cards appear and go at once, without fading or sliding. Recommended: off, "
          "unless motion on screen bothers you.",
          "Les menus, la barre et les cartes paraissent et s'en vont d'un coup, sans fondu ni glissement. "
          "Recommandé : désactivé, sauf si le mouvement à l'écran vous gêne."},
    Entry{"Accent colour", "Couleur d'accent"},
    Entry{"Accent", "Accent"},
    Entry{"Colour of the progress bar, of checked boxes and of chosen items. Green, amber and red stay for "
          "recommended choices, warnings and errors. Recommended: the theme's, the first one.",
          "Couleur de la barre de lecture, des cases cochées et des éléments choisis. Le vert, l'ambre et le "
          "rouge restent aux choix recommandés, aux avertissements et aux erreurs. Recommandé : celle du "
          "thème, la première."},
    Entry{"Cyan", "Cyan"},
    Entry{"Blue", "Bleu"},
    Entry{"Violet", "Violet"},
    Entry{"Sakura pink", "Rose sakura"},
    Entry{"Interface size", "Taille de l'interface"},
    Entry{"Progress bar", "Barre de lecture"},
    Entry{"Previews on the progress bar", "Aperçus sur la barre de lecture"},
    Entry{"Shows a small picture of the video when the mouse is over the progress bar. The picture is the "
          "nearest "
          "keyframe, a few seconds before or at the pointed time. It uses one processor core while "
          "the mouse is over the bar, nothing otherwise. Not for HDR videos. Recommended: off.",
          "Montre une petite image de la vidéo quand la souris survole la barre de lecture. L'image est "
          "l'image "
          "clé la plus proche, au moment visé ou quelques secondes avant. Elle occupe un cœur du processeur "
          "tant que la souris survole la barre, rien sinon. Pas pour les vidéos HDR. Recommandé : "
          "désactivé."},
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
    Entry{"The episodes of this folder advance this series in your lists, each once watched to 85%.",
          "Les épisodes de ce dossier font avancer cette série dans vos listes, chacun une fois regardé à 85 "
          "%."},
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
    Entry{"When the chapters do not mark them, the player asks AniSkip, a shared database of skip times, "
          "before it compares episodes. The series title read from the file name goes to AniList, then its "
          "MyAnimeList number, the "
          "episode number and the video length go to AniSkip; nothing else leaves the computer. Recommended: "
          "off, it uses the Internet.",
          "Quand les chapitres ne les marquent pas, le lecteur demande à AniSkip, une base partagée de "
          "génériques à passer, avant de comparer les épisodes. Le titre de la série, lu dans le nom du "
          "fichier, part vers "
          "AniList, puis son numéro MyAnimeList, le numéro de l'épisode et la durée de la vidéo partent vers "
          "AniSkip ; rien d'autre ne sort de l'ordinateur. Recommandé : désactivé, il passe par Internet."},
    Entry{"Ask AnimeThemes", "Demander à AnimeThemes"},
    Entry{
        "Finds them by their music, when the chapters and AniSkip do not give them. The player downloads the "
        "opening and ending of the series from AnimeThemes (a few MB each) and looks for them in the sound "
        "of "
        "the episode, before it compares episodes. Only the series title (to "
        "AniList) and its MyAnimeList number (to AnimeThemes) leave the computer. Recommended: off, it uses "
        "the Internet.",
        "Les retrouve par leur musique, quand les chapitres et AniSkip ne les donnent pas. Le lecteur "
        "télécharge l'opening et l'ending de la série depuis AnimeThemes (quelques Mo chacun) et les cherche "
        "dans le son de l'épisode, avant de comparer les épisodes. Seuls le "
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
    Entry{"At 85% of an episode, its number goes to your AniList list. At least 2 minutes of it must have "
          "been watched (less if it is short), and an episode watched again changes nothing. Each series of "
          "a folder is asked once, on a small card at the top left. Recommended: off, it uses "
          "the Internet.",
          "À 85 % d'un épisode, son numéro part dans votre liste AniList. Il faut en avoir regardé au moins "
          "2 minutes (moins s'il est court), et un épisode revu ne change rien. Chaque série d'un dossier "
          "est demandée une fois, sur une petite carte en haut à gauche. "
          "Recommandé : désactivé, il passe par Internet."},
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
    Entry{"Forgets the answer given for this video: the card asks again.",
          "Oublie la réponse donnée pour cette vidéo : la carte redemande la série."},
    Entry{"the service refused the key; connect again", "le service a refusé la clé ; reconnectez-vous"},
    Entry{"this is not the code AniList shows", "ce n'est pas le code que montre AniList"},
    Entry{"this address has no answer from MyAnimeList",
          "cette adresse ne porte pas de réponse de MyAnimeList"},
    Entry{"curl was not found on this computer", "curl est introuvable sur cet ordinateur"},
    Entry{"the key could not be saved", "la clé n'a pas pu être gardée"},
    Entry{"the browser did not come back in time", "le navigateur n'est pas revenu à temps"},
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
    Entry{"Colors", "Couleurs"},
    Entry{"All settings", "Tous les réglages"},
    Entry{"Every setting except the interface language goes back to its default; your anime list accounts "
          "stay connected. Undo brings the settings back until the panel closes.",
          "Tous les réglages sauf la langue de l'interface reviennent à leur valeur par défaut ; vos comptes "
          "de listes d'anime restent connectés. Annuler rétablit les réglages tant que le panneau reste "
          "ouvert."},
    Entry{"Yes, reset everything", "Oui, tout réinitialiser"},
    Entry{"Keep my settings", "Garder mes réglages"},
    Entry{"Reset all settings", "Tout réinitialiser"},
    Entry{"Undo", "Annuler"},
    Entry{"Redo", "Rétablir"},
    Entry{"Contrast", "Contraste"},
    Entry{"Custom", "Personnalisé"},
    Entry{"Debanding", "Débandage"},
    Entry{"Trim black bars", "Rogner les bandes noires"},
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
    Entry{"Nothing changes until \"Apply and start\".", "Rien ne change avant « Appliquer et commencer »."},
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
    Entry{
        "Copies the version, the system, the graphics card, the preset, the settings you changed, and the "
        "start and the end of the log (and of the one before it after a crash, an error or a restart, "
        "otherwise of the last session that crashed, up to three sessions back), with only the file names of "
        "your videos, then opens the report page. Paste the report there.",
        "Copie la version, le système, la carte graphique, le préréglage, les réglages que vous avez "
        "changés, le début et la fin du journal (et de celui d'avant après un plantage, une erreur ou un "
        "redémarrage, sinon de la dernière session qui a planté, jusqu'à trois sessions en arrière), avec le "
        "seul nom des fichiers de vos vidéos, puis ouvre la page de signalement. Collez-y le rapport."},
    Entry{"Report copied. Paste it into the page that opened.",
          "Rapport copié. Collez-le dans la page qui s'est ouverte."},
    Entry{"Report copied. Open {} and paste it there.", "Rapport copié. Ouvrez {} et collez-le."},
    Entry{"Open the log folder", "Ouvrir le dossier du journal"},
    Entry{"Open the console", "Ouvrir la console"},
    Entry{
        "Shows the messages and the errors of the player as they come, to read or copy them. The key under "
        "Escape opens and closes it too.",
        "Affiche les messages et les erreurs du lecteur au fur et à mesure, pour les lire ou les copier. La "
        "touche sous Échap l'ouvre et la ferme aussi."},
    Entry{"Console", "Console"},
    Entry{"Everything", "Tout"},
    Entry{"Warnings and errors ({})", "Avertissements et erreurs ({})"},
    Entry{"Copy", "Copier"},
    Entry{"Copies the lines shown, to paste them where you ask for help. Of your videos, they only give the "
          "file names. For a bug, \"Report a problem\" (General > Application) also gives your card and your "
          "settings.",
          "Copie les lignes affichées, à coller là où vous demandez de l'aide. De vos vidéos, elles ne "
          "donnent que le nom des fichiers. Pour un bug, « Signaler un problème » (Général > Application) "
          "donne aussi votre carte et vos réglages."},
    Entry{"No warning and no error among the last messages.",
          "Aucun avertissement ni erreur parmi les derniers messages."},
    Entry{"No message yet.", "Aucun message pour l'instant."},
    Entry{"Copied", "Copié"},
    Entry{"This folder could not be opened: {}", "Ce dossier n'a pas pu être ouvert : {}"},
    Entry{"SDR", "SDR"},
    Entry{"SPAN reloads (prepared the first time for this size)",
          "SPAN est rechargé (préparé la première fois pour cette taille)"},
    Entry{"the precision switches to {} (prepared the first time for this size)",
          "la précision passe en {} (préparé la première fois pour cette taille)"},
    Entry{"Limit rapid flashes", "Limiter les flashs rapides"},
    Entry{"Bright lights (experimental)", "Lumières vives (expérimental)"},
    Entry{"Flashes", "Flashs"},
    Entry{"the kernels are checked", "les noyaux sont vérifiés"},
    Entry{"the kernels serve without their check", "les noyaux servent sans vérification"},
    Entry{"Check the kernels", "Vérifier les noyaux"},
    Entry{"Raise the card's clock in motion", "Accélérer la carte pendant le mouvement"},
    Entry{"Left alone, a Radeon lowers its clock during a video, and interpolation then makes fewer frames. "
          "Kirari "
          "asks the card for a steady high clock while the picture moves and the card falls behind, and "
          "gives it back "
          "on still shots. The card uses more power during motion. Recommended: on.",
          "Laissée seule, une Radeon baisse sa fréquence pendant une vidéo, et l'interpolation crée alors "
          "moins "
          "d'images. Kirari demande à la carte une fréquence haute et stable tant que l'image bouge et que "
          "la carte "
          "ne suit pas, et la lui rend sur les plans fixes. La carte consomme plus pendant le mouvement. "
          "Recommandé : activé."},
    Entry{
        "The first time a model opens at a given size, each layer is compared with the plain kernel and "
        "the network's precision is judged; a wrong or too lossy layer falls back. Off: nothing is checked, "
        "interpolation and stabilization keep full-precision sums, and the upscaler can take a quarter more "
        "time. Recommended: on.",
        "La première fois qu'un modèle s'ouvre à une taille donnée, chaque couche est comparée au noyau "
        "simple et la précision du réseau est jugée ; une couche fausse ou trop imprécise se replie. "
        "Désactivé : rien n'est vérifié, l'interpolation et la stabilisation gardent des sommes en "
        "pleine précision, et l'agrandissement peut prendre un quart de temps en plus. Recommandé : activé."},
    Entry{
        "The first time a model opens at a given size (upscaler, stabilization, interpolation), its picture "
        "is "
        "compared with the Vulkan engine's reference. If our CUDA kernels give a wrong picture on this card, "
        "Vulkan takes over; a wrong picture already found stays refused with this box off. Recommended: on.",
        "La première fois qu'un modèle s'ouvre à une taille donnée (agrandissement, stabilisation, "
        "interpolation), "
        "son image est comparée à la référence du moteur Vulkan. Si nos noyaux CUDA donnent une image fausse "
        "sur "
        "cette carte, Vulkan prend le relais ; une image fausse déjà constatée reste refusée case décochée. "
        "Recommandé : activé."},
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
    Entry{"fused DistilDRBA (prepared the first time for this size)",
          "DistilDRBA fusionné (préparé la première fois pour cette taille)"},
    Entry{"fused RIFE (prepared the first time for this size)",
          "RIFE fusionné (préparé la première fois pour cette taille)"},
    Entry{"libplacebo default", "Défaut de libplacebo"},
    Entry{"the RIFE model loads (prepared the first time for this size)",
          "le modèle RIFE est chargé (préparé la première fois pour cette taille)"},
    Entry{"the GMFSS version changes (prepared the first time for this size)",
          "la version de GMFSS change (préparée la première fois pour cette taille)"},
    Entry{"the interpolation engine changes", "le moteur d'interpolation change"},
    Entry{"the interpolation warp turns Catmull-Rom", "le warp de l'interpolation passe en Catmull-Rom"},
    Entry{"the interpolation warp turns bilinear", "le warp de l'interpolation repasse en bilinéaire"},
    Entry{"held drawings are smoothed (frames read ahead)",
          "les dessins tenus sont lissés (images lues en avance)"},
    Entry{"held drawings keep their rhythm", "les dessins tenus gardent leur rythme"},
    Entry{"the frame ring grows for this interpolation",
          "l'anneau d'images s'agrandit pour cette interpolation"},
    Entry{"the interpolation engine loads (prepared the first time for this size)",
          "le moteur d'interpolation est chargé (préparé la première fois pour cette taille)"},
    Entry{"the output device changes", "l'appareil de sortie change"},
    Entry{"night mode changes", "le mode nuit change"},
    Entry{"the audio and subtitle tracks are chosen again",
          "les pistes audio et de sous-titres sont choisies à nouveau"},
    Entry{"the working resolution changes", "la résolution de travail change"},
    Entry{"warp order follows the output", "l'ordre du warp suit la sortie"},
    Entry{"warp runs after SPAN", "le warp passe après SPAN"},
    Entry{"warp runs before SPAN", "le warp passe avant SPAN"},
    Entry{"whole DistilDRBA instead of fused DistilDRBA",
          "DistilDRBA entier à la place du DistilDRBA fusionné"},
    Entry{"whole RIFE instead of fused RIFE", "RIFE entier à la place du RIFE fusionné"},
    Entry{"{} cannot be read: this session starts from the default settings. Only what you change is saved, "
          "once the file reads again",
          "{} ne peut pas être lu : la séance part des réglages par défaut. Seul ce que vous changez est "
          "enregistré, quand le fichier redevient lisible"},
    Entry{"Invalid settings in play.toml went back to their default: {}",
          "Réglages invalides de play.toml remis à leur défaut : {}"},
    Entry{"play.toml was written by an older version: the settings went back to their default, the old file "
          "is kept as {}",
          "play.toml vient d'une version plus ancienne : les réglages sont revenus à leur défaut, l'ancien "
          "fichier est gardé sous {}"},
    Entry{"Settings cannot be saved: {}", "Les réglages ne peuvent pas être enregistrés : {}"},
    Entry{"This setting cannot be saved, its value is out of range: {}",
          "Ce réglage ne peut pas être enregistré, sa valeur est hors bornes : {}"},
    Entry{"Not calibrated on this display yet: Auto plays the settings estimated for this card.",
          "Pas encore calibré sur cet écran : Auto joue les réglages estimés pour cette carte."},
    Entry{"Up to date", "À jour"},
    Entry{"Your own settings play: the profile stays saved.",
          "Vos propres réglages sont utilisés : le profil reste enregistré."},
    Entry{"Back to the calibrated profile", "Revenir au profil calibré"},
    Entry{"Auto again, with the choices this profile was measured with. Your own settings are replaced.",
          "Auto à nouveau, avec les choix pour lesquels ce profil a été mesuré. Vos propres réglages sont "
          "remplacés."},
    Entry{"On battery, the card is slowed down: plug the PC in to calibrate.",
          "Sur batterie, la carte est ralentie : branchez le PC pour calibrer."},
    Entry{"Calibration trials", "Essais de la calibration"},
    Entry{"From the Fast level up, or once a calibration has held it, Auto upscales the picture. Unticked, "
          "the video plays at its own size. Recommended: on.",
          "À partir du niveau Rapide, ou dès qu'une calibration l'a tenu, Auto agrandit l'image. Décoché, la "
          "vidéo est lue à sa taille d'origine. Recommandé : activé."},
    Entry{"From the Fast level up, or once a calibration has held it, Auto adds frames up to the screen's "
          "refresh rate (RIFE). Unticked, the video keeps its own frame rate. Recommended: on.",
          "À partir du niveau Rapide, ou dès qu'une calibration l'a tenu, Auto ajoute des images jusqu'à la "
          "fréquence de l'écran (RIFE). Décoché, la vidéo garde sa propre cadence. Recommandé : activé."},
    Entry{
        "At the Economy level, Auto plays the video at its own size and frame rate. \"Calibrate now\" "
        "measures whether this card can do more; the wizard (General > Application) also lets you choose "
        "what to measure.",
        "Au niveau Économe, Auto lit la vidéo à sa taille et à sa cadence d'origine. « Calibrer maintenant » "
        "mesure si cette carte peut faire plus ; l'assistant (Général > Application) laisse aussi choisir "
        "ce qui est mesuré."},
    Entry{
        "Kirari plays a short test clip with several settings and keeps the finest this PC holds without "
        "stutter: usually one to two minutes, up to about six on a PC that is hard to measure. It measures "
        "the settings in use, without the FPS limit: changes not applied yet are discarded. Playback closes "
        "meanwhile, then resumes at the same spot.",
        "Kirari lit un court extrait de test avec plusieurs réglages et garde les plus beaux que ce PC "
        "tient sans saccade : souvent une à deux minutes, jusqu'à six environ sur un PC difficile à "
        "mesurer. La mesure porte sur les réglages en service, sans la « Limite de FPS » : les changements "
        "pas encore appliqués sont abandonnés. La lecture se ferme pendant ce temps, puis reprend au même "
        "endroit."},
    Entry{"Meanwhile, Auto plays the settings estimated for this card.",
          "En attendant, Auto joue les réglages estimés pour cette carte."},
});

}  // namespace

std::span<const Entry> french_settings() {
  return kSettingsPages;
}

}  // namespace kirari::app::play::i18n
