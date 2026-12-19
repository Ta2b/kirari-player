// French table of the first-launch wizard, the engines screen and the calibration (i18n_fr.h). Each entry:
// (English key, French).
#include <array>

#include "app/play/i18n/i18n_fr.h"

namespace kirari::app::play::i18n {
namespace {

constexpr std::array kWizardTexts{
    Entry{"Restore the settings from before the assistant", "Revenir aux réglages d'avant l'assistant"},
    Entry{
        "Puts back every setting as it was when the assistant last started, and undoes what it chose. The "
        "calibration it measured stays for the Auto preset.",
        "Remet chaque réglage tel qu'il était quand l'assistant a commencé, et défait ce qu'il a choisi. La "
        "calibration qu'il a mesurée reste pour le préréglage Auto."},
    Entry{"Natural", "Naturel"},
    Entry{"Crisper lines, a little harsher; a matter of taste. Recommended.",
          "Des traits plus nets, un peu plus durs ; une affaire de goût. Recommandé."},
    Entry{"How the sharper picture draws lines. Both cost the same.",
          "Comment l'image plus nette trace les traits. Les deux coûtent pareil."},
    Entry{"Removed first, so that the card keeps up with the rest.",
          "Retiré en premier, pour que la carte tienne le reste."},
    Entry{"Play the next episode", "Lancer l'épisode suivant"},
    Entry{"Redraws the video at twice its size: firm lines and less blur on a big screen. Recommended: on.",
          "Redessine la vidéo à deux fois sa taille : des traits fermes et moins de flou sur un grand écran. "
          "Recommandé : activé."},
    Entry{"Apply and start", "Appliquer et commencer"},
    Entry{"What you watch", "Ce que vous regardez"},
    Entry{"Your picture", "Votre image"},
    Entry{"Finishing touches", "Finitions"},
    Entry{"Measuring your card", "Kirari mesure votre carte"},
    Entry{"Your settings", "Vos réglages"},
    Entry{"Opening and ending: offered, found online too (General > Online)",
          "Opening et ending : proposés, cherchés aussi en ligne (Général > En ligne)"},
    Entry{"Opening and ending: offered, found on this computer (General > Application)",
          "Opening et ending : proposés, trouvés sur cet ordinateur (Général > Application)"},
    Entry{"Sharper picture", "Image plus nette"},
    Entry{"Smoother motion", "Mouvement plus fluide"},
    Entry{"Less flicker", "Moins de scintillement"},
    Entry{"HDR colours", "Couleurs HDR"},
    Entry{"Played during every trial: the measures above include it.",
          "Joué pendant chaque essai : les mesures ci-dessus le comprennent."},
    Entry{"The card does not keep up with it at any size.", "La carte ne le tient à aucune taille."},
    Entry{"The card does not keep up with it on top of the rest.",
          "La carte ne le tient pas en plus du reste."},
    Entry{"{:.1f} frames per second for {:.0f}", "{:.1f} images par seconde pour {:.0f}"},
    Entry{"{}p working size · {}", "taille de travail {}p · {}"},
    Entry{"A Skip button while the opening or the ending plays. Recommended: on.",
          "Un bouton Passer pendant l'opening ou l'ending. Recommandé : activé."},
    Entry{"A notification when a new version is out; you install it yourself. Recommended: on.",
          "Une notification quand une nouvelle version sort ; vous l'installez vous-même. Recommandé : "
          "activé."},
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
    Entry{"Cancel and keep the estimate", "Annuler et garder l'estimation"},
    Entry{"Customize", "Personnaliser"},
    Entry{"Done. The next screen shows what was kept.", "Terminé. L'écran suivant montre ce qui est gardé."},
    Entry{"Episodes", "Épisodes"},
    Entry{"Keep the recommended settings", "Garder les réglages recommandés"},
    Entry{"Kept", "Gardé"},
    Entry{"Removed", "Retiré"},
    Entry{"Kirari takes a few minutes to measure what this card plays smoothly, and keeps the finest. Say "
          "what you like first, or keep the recommended settings.",
          "Kirari prend quelques minutes pour mesurer ce que cette carte joue de façon fluide, et garde le "
          "plus fin. Dites d'abord ce que vous aimez, ou gardez les réglages recommandés."},
    Entry{"Kirari plays a short clip with what you ticked, from the finest settings down, and keeps the "
          "finest that stays smooth. The window may flicker.",
          "Kirari joue un court extrait avec ce que vous avez coché, des réglages les plus fins vers les "
          "plus légers, et garde le plus fin qui reste fluide. La fenêtre peut clignoter."},
    Entry{"Look", "Apparence"},
    Entry{"Look them up online too", "Les chercher aussi en ligne"},
    Entry{"Nothing to measure: neither a sharper picture nor smoother motion is ticked.",
          "Rien à mesurer : ni l'image plus nette ni le mouvement plus fluide ne sont cochés."},
    Entry{"Offer to skip them", "Proposer de les passer"},
    Entry{"When the video does not mark the opening and ending, the series title goes to AniList, then its "
          "MyAnimeList number, the episode number and the video length go to AniSkip and AnimeThemes. "
          "Recommended: off, nothing leaves the computer.",
          "Quand la vidéo ne marque pas l'opening et l'ending, le titre de la série part vers AniList, puis "
          "son numéro MyAnimeList, le numéro de l'épisode et la durée de la vidéo vers AniSkip et "
          "AnimeThemes. Recommandé : désactivé, rien ne quitte l'ordinateur."},
    Entry{"Sharper picture: off, as you chose", "Image plus nette : désactivée, comme choisi"},
    Entry{"Smoother motion: off, as you chose", "Mouvement plus fluide : désactivé, comme choisi"},
    Entry{"Steadies lines and colours that tremble from one frame to the next. Recommended: on.",
          "Stabilise les traits et les couleurs qui tremblent d'une image à l'autre. Recommandé : activé."},
    Entry{"Stops measuring: the settings estimated for this card are kept, and Kirari measures again in a "
          "week. Settings > Video > General can measure sooner.",
          "Arrête la mesure : les réglages estimés pour cette carte sont gardés, et Kirari mesure à nouveau "
          "dans une semaine. Paramètres > Vidéo > Général peut mesurer plus tôt."},
    Entry{"Tell me when a new version is out", "Me prévenir quand une nouvelle version sort"},
    Entry{"Every picture stage on, then the measure of this card: nothing to set. Recommended. Settings (p) "
          "can change everything later.",
          "Toutes les étapes de l'image activées, puis la mesure de cette carte : rien à régler. "
          "Recommandé. Les paramètres (p) changent tout ensuite."},
    Entry{"The measurement did not finish: the estimate for this card is kept (see log).",
          "La mesure n'a pas abouti : l'estimation pour cette carte est gardée (voir le journal)."},
    Entry{"Three short screens of tastes, then Kirari measures what this card plays smoothly with them. "
          "Recommended: if you know what you like.",
          "Trois courts écrans de goûts, puis Kirari mesure ce que cette carte joue de façon fluide avec "
          "eux. Recommandé : si vous savez ce que vous aimez."},
    Entry{"Tick what you like: Kirari then measures your card and keeps what it plays smoothly.",
          "Cochez ce que vous aimez : Kirari mesure ensuite votre carte et garde ce qu'elle joue de façon "
          "fluide."},
    Entry{"Videos open in Kirari on a double click. Kirari is added to \"Open with\" in any case. "
          "Recommended: your choice.",
          "Les vidéos s'ouvrent dans Kirari d'un double clic. Kirari s'ajoute à « Ouvrir avec » dans tous "
          "les cas. Recommandé : à votre choix."},
    Entry{"skipping is off", "le bouton Passer est désactivé"},
    Entry{"updated by your system", "mis à jour par votre système"},
    Entry{"Calibrating this machine", "Calibration de la machine"},
    Entry{"Only once, for a few minutes: Auto then plays the finest settings this PC holds smoothly.",
          "Une seule fois, pendant quelques minutes : Auto joue ensuite les réglages les plus fins que ce PC "
          "tient de façon fluide."},
    Entry{
        "On battery: the card is slowed down. Kirari measures it once the PC is plugged in, before a video.",
        "Sur batterie, la carte est ralentie : Kirari la mesure une fois le PC branché, avant une vidéo."},
    Entry{"New graphics card: calibrate this PC again (Video > General)",
          "Nouvelle carte graphique : refaites la calibration de ce PC (Vidéo > Général)"},
    Entry{"Machine calibration failed: settings unchanged (see log)",
          "La calibration de la machine a échoué : réglages inchangés (voir le journal)"},
    Entry{"Default video player: asked at the end of the assistant (General > Application)",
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
    Entry{"Everything can be changed later in Settings (p). To redo this: kirari --first-run.",
          "Tout se change ensuite dans les paramètres (p). Pour le refaire : kirari --first-run."},
    Entry{"Languages", "Langues"},
    Entry{"Languages: skipped (Languages > Languages)", "Langues : sauté (Langues > Langues)"},
    Entry{"Loading the engine", "Chargement du moteur"},
    Entry{"Loading", "Chargement"},
    Entry{"Loading the engines", "Chargement des moteurs"},
    Entry{"Opening the export", "Ouverture de l'export"},
    Entry{"Next", "Suivant"},
    Entry{"{} is not available here: {}", "{} n'est pas disponible ici : {}"},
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
    Entry{"notify me", "me prévenir"},
    Entry{"{} is chosen but does not open on this GPU (see log): {} replaces it.",
          "{} est choisi mais ne s'ouvre pas sur ce GPU (journal) : {} le remplace."},
    Entry{"{} needs a newer graphics driver: update it. {} replaces it until then.",
          "{} demande un pilote graphique plus récent : mettez-le à jour. {} le remplace d'ici là."},
    Entry{"Original (marked by the file)", "Originale (indiquée par le fichier)"},
    Entry{"Original version, subtitled", "VO sous-titrée"},
    Entry{"Dubbed in my language", "Doublée dans ma langue"},
    Entry{"Custom (Advanced)", "Personnalisé (Avancé)"},
    Entry{"1st choice", "1er choix"},
    Entry{"2nd choice", "2e choix"},
    Entry{"3rd choice", "3e choix"},
    Entry{"4th choice", "4e choix"},
    Entry{"5th choice", "5e choix"},
    Entry{"My language", "Ma langue"},
    Entry{"The language of your subtitles, or of the dub. Recommended: the system language, which is "
          "the default.",
          "La langue de vos sous-titres, ou du doublage. Recommandé : la langue du système, qui est le "
          "défaut."},
    Entry{"I prefer", "Je préfère"},
    Entry{"Original version: the audio the file marks as original, else Japanese, else Chinese, with "
          "subtitles in your language, else Japanese with English subtitles, else your dub.\n"
          "Dubbed: your language without subtitles, else the original version.\n"
          "Recommended: original version.",
          "VO : l'audio que le fichier indique comme original, sinon le japonais, sinon le chinois, avec des "
          "sous-titres dans votre langue, sinon le japonais sous-titré en anglais, sinon votre doublage.\n"
          "Doublée : votre langue sans sous-titres, sinon la VO.\n"
          "Recommandé : VO."},
    Entry{"Tracks chosen one by one in Advanced. Pick a version to go back to the automatic choice.",
          "Pistes choisies une à une dans Avancé. Choisissez une version pour revenir au choix automatique."},
    Entry{"Picked when a file opens: the first choice whose audio and subtitles are both in the file. Change "
          "the current track from the bar.",
          "Pris à l'ouverture d'un fichier : le premier choix dont l'audio et les sous-titres sont tous deux "
          "dans le fichier. La piste en cours se change depuis la barre."},
    Entry{"Show the exact track choices", "Voir le choix exact des pistes"},
    Entry{"Recommended: {} (level {} of this card).", "Recommandé : {} (niveau {} de cette carte)."},
    Entry{"upscaling off", "agrandissement éteint"},
    Entry{"the default model", "le modèle par défaut"},
    Entry{"the source, up to 1080p", "la source, jusqu'à 1080p"},
    Entry{"interpolation off", "interpolation éteinte"},
    Entry{"HDR grade only: upscaling and interpolation stay off, the card keeps up with any video.",
          "Le grade HDR seul : l'agrandissement et l'interpolation restent éteints, la carte suit toute "
          "vidéo."},
    Entry{"HDR grade, upscaling from 540p and interpolation up to the display refresh rate.",
          "Grade HDR, agrandissement depuis 540p et interpolation jusqu'à la fréquence de l'écran."},
    Entry{"HDR grade, upscaling from 720p and interpolation up to the display refresh rate.",
          "Grade HDR, agrandissement depuis 720p et interpolation jusqu'à la fréquence de l'écran."},
    Entry{"HDR grade, upscaling from the source up to 1080p with the finest models, and interpolation up to "
          "the display refresh rate.",
          "Grade HDR, agrandissement depuis la source jusqu'à 1080p avec les modèles les plus fins, et "
          "interpolation jusqu'à la fréquence de l'écran."},
    Entry{"Languages: {}, dubbed (Languages > Languages)", "Langues : {}, doublé (Langues > Langues)"},
    Entry{"Languages: {}, original version with subtitles (Languages > Languages)",
          "Langues : {}, VO sous-titrée (Langues > Langues)"},
    Entry{"Languages: chosen track by track (Languages > Languages)",
          "Langues : choisies piste par piste (Langues > Langues)"},
};

}  // namespace

std::span<const Entry> french_wizard() {
  return kWizardTexts;
}

}  // namespace kirari::app::play::i18n
