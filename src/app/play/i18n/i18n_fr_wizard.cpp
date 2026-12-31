// French table of the first-launch wizard, the engines screen and the calibration (i18n_fr.h). Each entry:
// (English key, French).
#include <array>

#include "app/play/i18n/i18n_fr.h"

namespace kirari::app::play::i18n {
namespace {

// to_array, not std::array's deduction: clang folds that one and stops at 256 entries.
constexpr auto kWizardTexts = std::to_array<Entry>({
    Entry{"Kirari checks for a new version in the background and offers it at the next launch: Install now, "
          "Skip this version or Remind me later. Settings > General > Application can also install updates "
          "without asking. Recommended: on.",
          "Kirari cherche une nouvelle version en arrière-plan et la propose au lancement suivant : "
          "Installer maintenant, Ignorer cette version ou Me le rappeler plus tard. Paramètres > Général > "
          "Application peut aussi installer les mises à jour sans demander. Recommandé : activé."},
    Entry{"ask before installing", "demander d'abord"},
    Entry{"Restore the settings from before the wizard", "Revenir aux réglages d'avant l'assistant"},
    Entry{
        "Puts back every setting as it was when the wizard last started, and undoes what it chose. The "
        "calibration it measured stays for the Auto preset.",
        "Remet chaque réglage tel qu'il était quand l'assistant a commencé, et défait ce qu'il a choisi. La "
        "calibration qu'il a mesurée reste pour le préréglage Auto."},
    Entry{"Natural", "Naturel"},
    Entry{"Crisper lines, a little harsher; a matter of taste. Recommended.",
          "Des traits plus nets, un peu plus durs ; une affaire de goût. Recommandé."},
    Entry{"How the sharper picture draws lines. Both cost the same.",
          "Comment l'image plus nette trace les traits. Les deux coûtent pareil."},
    Entry{"Play the next episode", "Lancer l'épisode suivant"},
    Entry{"Keep Kirari up to date", "Garder Kirari à jour"},
    Entry{"installed automatically", "installées automatiquement"},
    Entry{"Redraws the video at twice its size: firm lines and less blur on a big screen. Recommended: on.",
          "Redessine la vidéo à deux fois sa taille : des traits fermes et moins de flou sur un grand écran. "
          "Recommandé : activé."},
    Entry{"Apply and start", "Appliquer et commencer"},
    Entry{"What you watch", "Ce que vous regardez"},
    Entry{"Your picture", "Votre image"},
    Entry{"Firm lines and less blur on a big screen.",
          "Des traits fermes et moins de flou sur un grand écran."},
    Entry{"Frames added in between: pans and movement flow.",
          "Des images ajoutées entre les autres : les travellings et les gestes coulent."},
    Entry{"Lines and colours stop trembling from one frame to the next.",
          "Les traits et les couleurs ne tremblent plus d'une image à l'autre."},
    Entry{"Brighter highlights and deeper colours.",
          "Des lumières plus vives et des couleurs plus profondes."},
    Entry{"Finishing touches", "Finitions"},
    Entry{"Your settings", "Vos réglages"},
    Entry{"Opening and ending: offered, found online too (General > Online)",
          "Opening et ending : proposés, cherchés aussi en ligne (Général > En ligne)"},
    Entry{"Opening and ending: offered, found on this computer (General > Application)",
          "Opening et ending : proposés, trouvés sur cet ordinateur (Général > Application)"},
    Entry{"Sharper picture", "Image plus nette"},
    Entry{"Smoother motion", "Mouvement plus fluide"},
    Entry{"HDR colours", "Couleurs HDR"},
    Entry{"Played during every trial: the measures above include it.",
          "Joué pendant chaque essai : les mesures ci-dessus le comprennent."},
    Entry{"Could not run in every trial: the measures above do not all include it.",
          "N'a pas pu jouer dans chaque essai : les mesures ci-dessus ne la comprennent pas toutes."},
    Entry{"Its trials could not run in full on this PC ({}).",
          "Ses essais n'ont pas pu jouer en entier sur ce PC ({})."},
    Entry{"The card does not keep up with it alongside the rest.", "La carte ne le tient pas avec le reste."},
    Entry{"The card does not keep up with it on top of the rest.",
          "La carte ne le tient pas en plus du reste."},
    Entry{"This display, at {:.0f} Hz, shows no frame in between: nothing to measure.",
          "Cet écran, à {:.0f} Hz, ne montre aucune image intermédiaire : rien à mesurer."},
    Entry{"this display shows no frame in between, there is nothing to measure",
          "cet écran ne montre aucune image intermédiaire, il n'y a rien à mesurer"},
    Entry{"{:.1f} frames per second for {:.0f}", "{:.1f} images par seconde pour {:.0f}"},
    Entry{"{}p working size · {}", "taille de travail {}p · {}"},
    Entry{"A Skip button while the opening or the ending plays. Recommended: on.",
          "Un bouton Passer pendant l'opening ou l'ending. Recommandé : activé."},
    Entry{"Adds frames in between, up to the rate of the display: pans and movement flow. Some prefer anime "
          "at its own rhythm. Recommended: on.",
          "Ajoute des images intermédiaires, jusqu'à la fréquence de l'écran : panoramiques et mouvements "
          "coulent. Certains préfèrent l'anime à son propre rythme. Recommandé : activé."},
    Entry{
        "At the end of an episode, the next one in the folder starts after a short countdown. Recommended: "
        "on.",
        "À la fin d'un épisode, le suivant du dossier démarre après un court décompte. Recommandé : activé."},
    Entry{"Brighter highlights and deeper colours on this HDR display, the same from one scene to the next. "
          "Recommended: on.",
          "Des éclats plus lumineux et des couleurs plus profondes sur cet écran HDR, les mêmes d'une scène "
          "à l'autre. Recommandé : activé."},
    Entry{"Customize", "Personnaliser"},
    Entry{"Done. The next screen shows what was kept.", "Terminé. L'écran suivant montre ce qui est gardé."},
    Entry{"Episodes", "Épisodes"},
    Entry{"Keep the recommended settings", "Garder les réglages recommandés"},
    Entry{"Kept", "Gardé"},
    Entry{"Removed", "Retiré"},
    Entry{"Look", "Apparence"},
    Entry{"Look them up online too", "Les chercher aussi en ligne"},
    Entry{"Nothing to measure: neither a sharper picture nor smoother motion is ticked.",
          "Rien à mesurer : ni l'image plus nette ni le mouvement plus fluide ne sont cochés."},
    Entry{"When the video does not mark the opening and ending, the series title goes to AniList, then its "
          "MyAnimeList number goes to AniSkip and AnimeThemes; the episode number and the video length go to "
          "AniSkip only. Recommended: off, nothing leaves the computer.",
          "Quand la vidéo ne marque pas l'opening et l'ending, le titre de la série part vers AniList, puis "
          "son numéro MyAnimeList vers AniSkip et AnimeThemes ; le numéro de l'épisode et la durée de la "
          "vidéo partent vers AniSkip seulement. Recommandé : désactivé, rien ne quitte l'ordinateur."},
    Entry{"Sharper picture: off, as you chose", "Image plus nette : désactivée, comme choisi"},
    Entry{"Smoother motion: off, as you chose", "Mouvement plus fluide : désactivé, comme choisi"},
    Entry{"Videos open in Kirari on a double click. Kirari is added to \"Open with\" in any case. "
          "Recommended: your choice.",
          "Les vidéos s'ouvrent dans Kirari d'un double clic. Kirari s'ajoute à « Ouvrir avec » dans tous "
          "les cas. Recommandé : à votre choix."},
    Entry{
        "Videos open in Kirari on a double click. Windows asks you to confirm: at the end, its settings "
        "open, and \"Set default\" is at the top of the page. Kirari is added to \"Open with\" in any case. "
        "Recommended: your choice.",
        "Les vidéos s'ouvrent dans Kirari d'un double clic. Windows demande une confirmation : à la fin, "
        "ses paramètres s'ouvrent, et « Définir par défaut » est en haut de la page. Kirari s'ajoute à "
        "« Ouvrir avec » dans tous les cas. Recommandé : à votre choix."},
    Entry{"skipping is off", "le bouton Passer est désactivé"},
    Entry{"Default video player: asked at the end of the wizard (General > Application)",
          "Lecteur vidéo par défaut : demandé à la fin de l'assistant (Général > Application)"},
    Entry{"Make it the default video player", "En faire le lecteur vidéo par défaut"},
    Entry{" · Tensor cores", " · cœurs Tensor"},
    Entry{" · matrix units (WMMA)", " · unités matricielles (WMMA)"},
    Entry{"Back", "Précédent"},
    Entry{"Cancel", "Annuler"},
    Entry{"Display {}p · {:.0f} Hz", "Écran {}p · {:.0f} Hz"},
    Entry{"Display {}p", "Écran {}p"},
    Entry{"{} GB", "{} Go"},
    Entry{"{} MB", "{} Mo"},
    Entry{"active", "actif"},
    Entry{"inactive", "inactif"},
    Entry{"Engine", "Moteur"},
    Entry{"Estimated level: {}", "Niveau estimé : {}"},
    Entry{"Everything can be changed later in Settings (p). To redo this: Run the wizard again, in General > "
          "Application.",
          "Tout se change ensuite dans les paramètres (p). Pour le refaire : Relancer l'assistant, dans "
          "Général > Application."},
    Entry{"Languages", "Langues"},
    Entry{"Languages: skipped (Languages > Languages)", "Langues : sauté (Langues > Langues)"},
    Entry{"Loading the engine", "Chargement du moteur"},
    Entry{"Loading", "Chargement"},
    Entry{"Loading the engines", "Chargement des moteurs"},
    Entry{"Opening the export", "Ouverture de l'export"},
    Entry{"Next", "Suivant"},
    Entry{"{} is not available here: {}", "{} n'est pas disponible ici : {}"},
    Entry{"{} is not available yet: {}. Kirari takes it once the driver is updated.",
          "{} n'est pas encore disponible : {}. Kirari le prendra une fois le pilote mis à jour."},
    Entry{"{}: recommended for this card but not selected. Playback will use a slower engine.",
          "{} : recommandé pour cette carte mais pas coché. La lecture prendra un moteur plus lent."},
    Entry{"Engines: {}", "Moteurs : {}"},
    Entry{"NVIDIA driver {}.{:02} is too old: CUDA needs {}.{:02} or newer",
          "pilote NVIDIA {}.{:02} trop ancien : CUDA demande le {}.{:02} ou plus récent"},
    Entry{"CUDA needs the NVIDIA driver (nvidia or nvidia-open)",
          "CUDA demande le pilote de NVIDIA (nvidia ou nvidia-open)"},
    Entry{"{}: {} replaces it.", "{} : {} le remplace."},
    Entry{"Skip", "Passer"},
    Entry{"Cancel and watch", "Annuler et regarder"},
    Entry{"Unknown GPU", "GPU inconnu"},
    Entry{"Updates: {} (General > Application)", "Mises à jour : {} (Général > Application)"},
    Entry{"Welcome", "Bienvenue"},
    Entry{"not in this build", "absent de cette version"},
    Entry{"bundled with the player", "livré avec le lecteur"},
    Entry{"neither CUDA nor Vulkan chosen: no SPAN or RIFE", "ni CUDA ni Vulkan choisis : ni SPAN ni RIFE"},
    Entry{"never", "jamais"},
    Entry{"{} is chosen but does not open on this GPU (see log): {} replaces it.",
          "{} est choisi mais ne s'ouvre pas sur ce GPU (journal) : {} le remplace."},
    Entry{"CUDA is chosen but needs an NVIDIA RTX card: {} replaces it.",
          "CUDA est choisi mais demande une carte NVIDIA RTX : {} le remplace."},
    Entry{"{} needs a newer graphics driver: update it. {} replaces it until then.",
          "{} demande un pilote graphique plus récent : mettez-le à jour. {} le remplace d'ici là."},
    Entry{"Original (marked by the file)", "Originale (indiquée par le fichier)"},
    Entry{"Original, subtitled", "VO sous-titrée"},
    Entry{"Dubbed", "Doublée"},
    Entry{"Tracks, in order of preference", "Pistes, par ordre de préférence"},
    Entry{"1st choice", "1er choix"},
    Entry{"2nd choice", "2e choix"},
    Entry{"3rd choice", "3e choix"},
    Entry{"4th choice", "4e choix"},
    Entry{"5th choice", "5e choix"},
    Entry{"My language", "Ma langue"},
    Entry{"The language of your subtitles, or of the dub. Recommended: the default, which is the system "
          "language if the list has it, otherwise English.",
          "La langue de vos sous-titres, ou du doublage. Recommandé : le choix par défaut, qui est la "
          "langue du système si la liste l'a, sinon l'anglais."},
    Entry{"I prefer", "Je préfère"},
    Entry{"The audio the file marks as original, else Japanese, else Chinese, with subtitles in your "
          "language, else Japanese with English subtitles, else your dub.",
          "L'audio que le fichier indique comme original, sinon le japonais, sinon le chinois, avec des "
          "sous-titres dans votre langue, sinon le japonais avec des sous-titres anglais, sinon votre "
          "doublage."},
    Entry{"The audio in your language without subtitles, else the original version.",
          "L'audio dans votre langue sans sous-titres, sinon la VO."},
    Entry{"Which tracks play when a file opens. Recommended: original version.",
          "Les pistes jouées à l'ouverture d'un fichier. Recommandé : la VO."},
    Entry{"Tracks chosen one by one in Advanced. Pick a version to go back to the automatic choice.",
          "Pistes choisies une à une dans Avancé. Choisissez une version pour revenir au choix automatique."},
    Entry{"Picked when a file opens: the first choice whose audio and subtitles are both in the file. Change "
          "the current track from the bar.",
          "Pris à l'ouverture d'un fichier : le premier choix dont l'audio et les sous-titres sont tous deux "
          "dans le fichier. La piste en cours se change depuis la barre."},
    Entry{"Show the exact track choices", "Voir le choix exact des pistes"},
    Entry{"Recommended: {} (level {} of this card).", "Recommandé : {} (niveau {} de cette carte)."},
    Entry{"Recommended: {} (measured on this PC).", "Recommandé : {} (mesuré sur ce PC)."},
    Entry{"Recommended: {} (this display shows no frame in between).",
          "Recommandé : {} (cet écran ne montre aucune image intermédiaire)."},
    Entry{"upscaling off", "agrandissement désactivé"},
    Entry{"the default model", "le modèle par défaut"},
    Entry{"the source, up to 1080p", "la source, jusqu'à 1080p"},
    Entry{"interpolation off", "interpolation désactivée"},
    Entry{"Auto plays: {}.", "Auto joue : {}."},
    Entry{"HDR grade", "étalonnage HDR"},
    Entry{"temporal stabilization", "stabilisation temporelle"},
    Entry{"upscaling from {}", "agrandissement depuis {}"},
    Entry{"upscaling from the source up to 1080p with the finest models",
          "agrandissement depuis la source jusqu'à 1080p avec les modèles les plus fins"},
    Entry{"interpolation up to the display refresh rate", "interpolation jusqu'à la fréquence de l'écran"},
    Entry{"Upscaling and interpolation stay off: the card keeps up with any video.",
          "L'agrandissement et l'interpolation restent désactivés : la carte suit toute vidéo."},
    Entry{"Languages: {}, dubbed (Languages > Languages)", "Langues : {}, doublé (Langues > Langues)"},
    Entry{"Languages: {}, original version with subtitles (Languages > Languages)",
          "Langues : {}, VO sous-titrée (Langues > Langues)"},
    Entry{"Languages: chosen track by track (Languages > Languages)",
          "Langues : choisies piste par piste (Langues > Langues)"},
    Entry{"The calibration did not finish", "La calibration n'a pas abouti"},
    Entry{"Calibration profile saved for this display", "Profil de calibration enregistré pour cet écran"},
    Entry{"Nothing held on this PC: Kirari plays the videos as they are, without upscaling or interpolation.",
          "Rien n'a tenu sur ce PC : Kirari lit les vidéos telles quelles, sans agrandissement ni "
          "interpolation."},
    Entry{"Measured on battery: the profile is not saved",
          "Mesuré sur batterie : le profil n'est pas enregistré"},
    Entry{"Measured, but the profile could not be saved",
          "Mesuré, mais le profil n'a pas pu être enregistré"},
    Entry{
        "The profile of this display could not be written (disk full, or a folder that cannot be written?): "
        "Auto keeps what it played. Measure again once this is fixed.",
        "Le profil de cet écran n'a pas pu être écrit (disque plein, ou dossier protégé en écriture ?) : "
        "Auto "
        "garde ce qu'il jouait. Mesurez à nouveau une fois le problème réglé."},
    Entry{
        "The PC ran on battery during the measure, which slows the card down: this profile is not saved and "
        "Auto keeps what it played. Measure again on mains power.",
        "Le PC était sur batterie pendant la mesure, ce qui ralentit la carte : ce profil n'est pas "
        "enregistré et Auto garde ce qu'il jouait. Mesurez à nouveau sur secteur."},
    Entry{"Sharper from {}p, smoother motion", "Plus net depuis {}p, mouvement plus fluide"},
    Entry{"Sharper from {}p", "Plus net depuis {}p"},
    Entry{"Smoother motion, the picture at its own size",
          "Mouvement plus fluide, image à sa taille d'origine"},
    Entry{"The video as it is", "La vidéo telle quelle"},
    Entry{", finest models", ", modèles les plus fins"},
    Entry{"{}p, {:.0f} Hz", "{}p, {:.0f} Hz"},
    Entry{"{}p", "{}p"},
    Entry{"sharper picture ticked", "image plus nette cochée"},
    Entry{"sharper picture unticked", "image plus nette décochée"},
    Entry{"smoother motion ticked", "mouvement plus fluide coché"},
    Entry{"smoother motion unticked", "mouvement plus fluide décoché"},
    Entry{"stabilization at full size", "stabilisation en pleine taille"},
    Entry{"stabilization at half size", "stabilisation en demi-taille"},
    Entry{"kernel check turned on", "vérification des noyaux activée"},
    Entry{"kernel check turned off", "vérification des noyaux désactivée"},
    Entry{"precision back to Balance", "précision revenue à Équilibre"},
    Entry{"precision set to Quality", "précision passée à Qualité"},
    Entry{"Kirari has not measured this PC yet.", "Kirari n'a pas encore mesuré ce PC."},
    Entry{"Kirari has not measured this PC on this display yet ({}).",
          "Kirari n'a pas encore mesuré ce PC sur cet écran ({})."},
    Entry{
        "The last measure was made by another version of Kirari, whose engines compute differently: it no "
        "longer applies.",
        "La dernière mesure vient d'une autre version de Kirari, dont les moteurs calculent autrement : elle "
        "ne s'applique plus."},
    Entry{"The graphics card changed since the last measure: {} instead of {}.",
          "La carte graphique a changé depuis la dernière mesure : {} au lieu de {}."},
    Entry{"Kirari now plays through CUDA instead of Vulkan: the measure made with Vulkan no longer applies.",
          "Kirari lit maintenant avec CUDA au lieu de Vulkan : la mesure faite avec Vulkan ne s'applique "
          "plus."},
    Entry{
        "Kirari now plays through Vulkan instead of CUDA: the measure made with CUDA no longer applies.",
        "Kirari lit maintenant avec Vulkan au lieu de CUDA : la mesure faite avec CUDA ne s'applique plus."},
    Entry{"The last measure ran on battery, with a slowed-down card.",
          "La dernière mesure a été faite sur batterie, avec une carte ralentie."},
    Entry{"Your choices changed since the last measure.", "Vos choix ont changé depuis la dernière mesure."},
    Entry{"Your choices changed since the last measure: {}.",
          "Vos choix ont changé depuis la dernière mesure : {}."},
    Entry{"{} · {} · display {}: {}", "{} · {} · écran {} : {}"},
    Entry{"Holds", "Tient"},
    Entry{"Does not hold", "Ne tient pas"},
    Entry{"Incomplete", "Incomplet"},
    Entry{"{} · could not run in full ({})", "{} · n'a pas pu jouer en entier ({})"},
    Entry{"{} · {:.1f} frames per second for {:.0f}", "{} · {:.1f} images par seconde pour {:.0f}"},
    Entry{"Calibrate now", "Calibrer maintenant"},
    Entry{"Stop", "Arrêter"},
    Entry{"Stopping…", "Arrêt en cours…"},
    Entry{"Apply the calibrated profile", "Appliquer le profil calibré"},
    Entry{"Trying: {}", "Essai : {}"},
    Entry{"Preparing the test clip", "Préparation de l'extrait de test"},
    Entry{"Calibrating Kirari for this PC", "Calibration de Kirari pour ce PC"},
    Entry{"a test player stopped without measuring (details in the log)",
          "un lecteur d'essai s'est arrêté sans mesurer (détails dans le journal)"},
    Entry{
        "a test player took too long to start: the card may still be preparing its engines",
        "un lecteur d'essai a mis trop longtemps à démarrer : la carte prépare peut-être encore ses moteurs"},
    Entry{"Why: {}. The settings stay as they were; you can calibrate again later.",
          "Raison : {}. Les réglages restent tels quels ; vous pourrez calibrer plus tard."},
    Entry{
        "Everything stays editable in the settings: Video > General > Calibration brings this profile back.",
        "Tout reste modifiable dans les réglages : Vidéo > Général > Calibration remet ce profil."},
    Entry{"{}:{:02} spent", "{}:{:02} écoulées"},
    Entry{"{}:{:02} spent · usually one to two minutes", "{}:{:02} écoulées · souvent une à deux minutes"},
    Entry{"{}:{:02} spent · longer on this PC; Stop keeps your settings",
          "{}:{:02} écoulées · plus long sur ce PC ; Arrêter garde vos réglages"},
    Entry{"Measure again", "Mesurer de nouveau"},
    Entry{"Calibration of Kirari for this PC", "Calibration de Kirari pour ce PC"},
    Entry{"Steadier picture", "Image plus stable"},
    Entry{"stabilization turned on", "stabilisation activée"},
    Entry{"stabilization turned off", "stabilisation coupée"},
    Entry{", stabilization", ", stabilisation"},
    Entry{"driver branch {}", "pilote branche {}"},
    Entry{"driver unknown", "pilote inconnu"},
    Entry{"engine unknown", "moteur inconnu"},
    Entry{"{} · {} · {} · display {}{}\n", "{} · {} · {} · écran {}{}\n"},
    Entry{" · on battery", " · sur batterie"},
    Entry{"Kept: {}\n\n", "Gardé : {}\n\n"},
    Entry{"did not play", "n'a pas joué"},
    Entry{"could not run in full ({})", "n'a pas pu jouer en entier ({})"},
    Entry{"stabilization", "stabilisation"},
    Entry{"interpolation", "interpolation"},
    Entry{"Copy the results", "Copier les résultats"},
    Entry{"Copied: paste them in a message, a forum post or a bug report.",
          "Copiés : collez-les dans un message, sur un forum ou dans un rapport de bug."},
    Entry{"Each trial and its frame rates, as a table to share. Nothing is sent anywhere.",
          "Chaque essai et ses images par seconde, en tableau à partager. Rien n'est envoyé nulle part."},
    Entry{"For an exact measure, leave games and other heavy applications closed until the end.",
          "Pour une mesure exacte, laissez les jeux et les applications lourdes fermés jusqu'à la fin."},
    Entry{"Measure without stabilization", "Mesurer sans la stabilisation"},
    Entry{"Stabilization costs the card a lot: without it, the stage removed above may fit. About one more "
          "minute.",
          "La stabilisation coûte beaucoup à la carte : sans elle, l'étape retirée plus haut peut passer. "
          "Environ une minute de plus."},
    Entry{"Settings for this PC", "Réglages pour ce PC"},
    Entry{"Kirari can then measure what this card plays smoothly, in one to two minutes, and keep the "
          "finest. Say what you like first, or keep the recommended settings.",
          "Kirari peut ensuite mesurer ce que cette carte joue sans saccade, en une à deux minutes, et "
          "garder le plus fin. Dites d'abord ce que vous aimez, ou gardez les réglages recommandés."},
    Entry{"Three short screens of tastes, then how to fit this PC: calibrate it, take the estimate for this "
          "card, or set it yourself. Recommended: if you know what you like.",
          "Trois courts écrans de goûts, puis comment régler ce PC : le calibrer, prendre l'estimation pour "
          "cette carte, ou régler vous-même. Recommandé : si vous savez ce que vous aimez."},
    Entry{
        "Tick what you like: Kirari then fits it to this PC, by a measure or by an estimate.",
        "Cochez ce que vous aimez : Kirari l'ajuste ensuite à ce PC, par une mesure ou par une estimation."},
    Entry{"How should Kirari set the picture on this PC? Settings (p) > Video > General can change it later.",
          "Comment Kirari doit-il régler l'image sur ce PC ? Paramètres (p) > Vidéo > Général pourra le "
          "changer plus tard."},
    Entry{"Calibrate this PC", "Calibrer ce PC"},
    Entry{"On battery, the card is slowed down and the measure would be wrong: plug the PC in to calibrate "
          "it, or choose another way.",
          "Sur batterie, la carte est ralentie et la mesure serait fausse : branchez le PC pour le calibrer, "
          "ou choisissez une autre option."},
    Entry{
        "Recommended. Kirari plays a short test clip with what you ticked and keeps the finest settings this "
        "PC holds without stutter: usually one to two minutes, up to about six on a PC that is hard to "
        "measure. The window may flicker; you can stop at any time.",
        "Recommandé. Kirari joue un court extrait de test avec ce que vous avez coché et garde les réglages "
        "les plus fins que ce PC tient sans saccade : en général une à deux minutes, jusqu'à six environ sur "
        "un PC difficile à mesurer. La fenêtre peut clignoter ; vous pouvez arrêter à tout moment."},
    Entry{"Use the estimated settings", "Utiliser les réglages estimés"},
    Entry{"No measure: Auto plays the settings estimated for this card, at once. Calibrate now, in Video > "
          "General, measures whenever you like.",
          "Sans mesure : Auto joue tout de suite les réglages estimés pour cette carte. Calibrer maintenant, "
          "dans Vidéo > Général, mesure quand vous voulez."},
    Entry{"I'll set it myself", "Je règle moi-même"},
    Entry{"Custom settings, from the estimate for this card: Kirari never changes them by itself (Video > "
          "General)",
          "Réglages Personnalisé, à partir de l'estimation pour cette carte : Kirari ne les change jamais de "
          "lui-même (Vidéo > Général)"},
    Entry{"Not calibrated: Auto plays the settings estimated for this card. Calibrate now, in Video > "
          "General, measures whenever you like.",
          "Pas calibré : Auto joue les réglages estimés pour cette carte. Calibrer maintenant, dans Vidéo > "
          "Général, mesure quand vous voulez."},
    Entry{"{} Auto plays the estimate for this card meanwhile; Calibrate now is in Video > General.",
          "{} En attendant, Auto joue l'estimation pour cette carte ; Calibrer maintenant est dans Vidéo > "
          "Général."},
    Entry{"Copied from Kirari {} · measured on {} (measure version {})\n",
          "Copié depuis Kirari {} · mesuré le {} (version de mesure {})\n"},
    Entry{"Did not finish: {}\n\n", "N'a pas abouti : {}\n\n"},
    Entry{"| Settings tried | Frames per second | 1 % low | Frames lost | Target | Verdict |\n",
          "| Réglages essayés | Images par seconde | 1 % bas | Images perdues | Cible | Verdict |\n"},
    Entry{"Did not play", "N'a pas joué"},
    Entry{"Stop saves nothing: the settings stay as they were.",
          "Arrêter n'enregistre rien : les réglages restent tels qu'ils étaient."},
    Entry{
        "The picture stages recommended for this card, then how to fit this PC: calibrate it, take the "
        "estimate for this card, or set it yourself. Recommended. Settings (p) can change everything later.",
        "Les étapes d'image recommandées pour cette carte, puis comment régler ce PC : le calibrer, prendre "
        "l'estimation pour cette carte, ou régler vous-même. Recommandé. Paramètres (p) peut tout changer "
        "plus tard."},
    Entry{"Temporal stabilization: steadies lines and colours that tremble from one frame to the next. "
          "Recommended on this card: on.",
          "Stabilisation temporelle : stabilise les traits et les couleurs qui tremblent d'une image à "
          "l'autre. Recommandé sur cette carte : activé."},
    Entry{"Temporal stabilization: steadies lines and colours that tremble from one frame to the next. "
          "Without CUDA it costs this card much more: recommended off.",
          "Stabilisation temporelle : stabilise les traits et les couleurs qui tremblent d'une image à "
          "l'autre. Sans CUDA, elle coûte beaucoup plus à cette carte : recommandé désactivé."},
    Entry{
        "Your video starts when the wizard ends: Use the estimated settings gets there at once.",
        "Votre vidéo démarre à la fin de l'assistant : Utiliser les réglages estimés y mène tout de suite."},
    Entry{"Keep the previous profile", "Garder le profil précédent"},
    Entry{"Auto keeps following the profile this display already had, not this measure.",
          "Auto continue de suivre le profil que cet écran avait déjà, pas cette mesure."},
    Entry{"Keep the calibrated profile", "Garder le profil calibré"},
    Entry{"Kirari starts from the estimate for this card, as Custom settings it never changes by itself. "
          "Settings (p) > Video sets each stage.",
          "Kirari part de l'estimation pour cette carte, en réglages Personnalisé qu'il ne change jamais de "
          "lui-même. Paramètres (p) > Vidéo règle chaque étape."},
    Entry{"The measurement did not finish: {}", "La mesure n'a pas abouti : {}"},
    Entry{"Stops measuring and saves nothing: the three ways come back, to calibrate later, take the "
          "estimate or set it yourself.",
          "Arrête la mesure sans rien enregistrer : les trois choix reviennent, pour calibrer plus tard, "
          "prendre l'estimation ou régler vous-même."},
    Entry{"Auto, calibrated: the profile measured on this display stays followed (Video > General)",
          "Auto, calibré : le profil mesuré sur cet écran reste suivi (Vidéo > Général)"},
    Entry{"Measures again with what you ticked and replaces the profile: usually one to two minutes, up to "
          "about six on a PC that is hard to measure. The window may flicker; you can stop at any time.",
          "Mesure à nouveau avec ce que vous avez coché et remplace le profil : souvent une à deux minutes, "
          "jusqu'à six environ sur un PC difficile à mesurer. La fenêtre peut clignoter ; vous pouvez "
          "arrêter à tout moment."},
    Entry{"Your video starts when the wizard ends: Keep the calibrated profile gets there at once.",
          "Votre vidéo démarre à la fin de l'assistant : Garder le profil calibré y mène tout de suite."},
    Entry{"Recommended. No measure: Auto keeps following the profile already measured on this display, at "
          "once. Calibrate now, in Video > General, measures whenever you like.",
          "Recommandé. Sans mesure : Auto continue tout de suite de suivre le profil déjà mesuré sur cet "
          "écran. Calibrer maintenant, dans Vidéo > Général, mesure quand vous voulez."},
    Entry{
        "No measure: Auto keeps following the profile already measured on this display, at once. It was "
        "measured with a different stabilization setting: it may ask too much of this card, or less than it "
        "can do. Calibrate now, in Video > General, measures whenever you like.",
        "Sans mesure : Auto continue tout de suite de suivre le profil déjà mesuré sur cet écran. Il a été "
        "mesuré avec un autre réglage de stabilisation : il peut trop demander à cette carte, ou moins "
        "qu'elle ne peut faire. Calibrer maintenant, dans Vidéo > Général, mesure quand vous voulez."},
    Entry{"It was measured with a different stabilization setting. Calibrate now, in Video > General, "
          "measures again with yours.",
          "Il a été mesuré avec un autre réglage de stabilisation. Calibrer maintenant, dans Vidéo > "
          "Général, mesure à nouveau avec le vôtre."},
});

}  // namespace

std::span<const Entry> french_wizard() {
  return kWizardTexts;
}

}  // namespace kirari::app::play::i18n
