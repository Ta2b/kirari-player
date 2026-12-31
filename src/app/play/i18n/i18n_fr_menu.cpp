// The settings menu, in the manner of Dolphin: tooltips, boxes, the Video > General, Upscaling, Interpolation
// and HDR tabs, and what the panel footer says.
#include <array>
#include <span>

#include "app/play/i18n/i18n_fr.h"

namespace kirari::app::play::i18n {
namespace {

// Settings menu: (English key, French).
constexpr std::array kMenuTexts{
    Entry{"GMFSS is the heaviest engine: a lower working resolution gives it many more frames per second "
          "(Upscaling > Working resolution, 720p or 540p).",
          "GMFSS est le moteur le plus lourd : une résolution de travail plus basse lui donne bien plus "
          "d'images par seconde (Agrandissement > Résolution de travail, 720p ou 540p)."},
    Entry{"Advanced", "Avancé"},
    Entry{"Speed:", "Vitesse :"},
    Entry{"Quality impact:", "Impact sur la qualité :"},
    Entry{"Recommended: {}", "Recommandé : {}"},
    Entry{"Applies by reloading the video.", "S'applique en rechargeant la vidéo."},
    Entry{"Applies by restarting the player.", "S'applique en relançant le lecteur."},
    Entry{"Reset to default", "Rétablir la valeur par défaut"},
    Entry{"Unavailable: {}", "Indisponible : {}"},
    Entry{"the source is already HDR", "la source est déjà en HDR"},
    Entry{"RIFE only", "RIFE seulement"},
    Entry{"RIFE and GMFSS only", "RIFE et GMFSS seulement"},
    Entry{"Auto mode only", "en mode Auto seulement"},
    Entry{"Version", "Version"},
    Entry{"The original, tested the longest. Every size, with CUDA or Vulkan.",
          "L'original, le plus éprouvé. Toutes les tailles, avec CUDA ou Vulkan."},
    Entry{"Newer training, same cost. More green tint on some flashes. On trial.",
          "Entraînement plus récent, même coût. Plus de voile vert sur certains flashs. À l'essai."},
    Entry{"The lightest: about 35 % less work at ×2, 12 % at ×7 (NVIDIA L4, 1080p). CUDA only, up to 2560 × "
          "1080. On trial.",
          "Le plus léger : environ 35 % de calcul en moins en ×2, 12 % en ×7 (NVIDIA L4, 1080p). CUDA "
          "seulement, jusqu'à 2560 × 1080. À l'essai."},
    Entry{"The networks that follow the motion and draw the in-between frames. Playback resumes at the same "
          "spot, to compare them on one scene. Recommended: Fortuna Union, or NeuFlow v2 if the card can't "
          "keep up.",
          "Les réseaux qui suivent le mouvement et dessinent les images intermédiaires. La lecture reprend "
          "au même endroit, pour les comparer sur une scène. Recommandé : Fortuna Union, ou NeuFlow v2 si la "
          "carte ne suit pas."},
    Entry{"Held drawings", "Dessins tenus"},
    Entry{"Keep poses", "Poses fixes"},
    Entry{"Smooth", "Lisser"},
    Entry{"Plain warp", "Warp simple"},
    Entry{"Characters animated on twos keep their rhythm while the background moves. Speed: slightly faster "
          "(held poses skip a pass).",
          "Les personnages animés en deux gardent leur rythme pendant que le décor bouge. Vitesse : un peu "
          "plus rapide (les poses tenues sautent une passe)."},
    Entry{
        "A drawing held for 2 to 6 frames glides into the next one. Changes the timing of the animation and "
        "reads more frames ahead.",
        "Un dessin tenu 2 à 6 images glisse vers le suivant. Change le rythme de l'animation et lit plus "
        "d'images à l'avance."},
    Entry{"Every frame is interpolated the same way.", "Chaque image est interpolée de la même façon."},
    Entry{"How RIFE and GMFSS treat drawings held for several frames. Recommended: Keep poses.",
          "Comment RIFE et GMFSS traitent les dessins tenus plusieurs images. Recommandé : Poses fixes."},
    Entry{"libplacebo's own filter: light and clean. Speed: no cost.",
          "Le filtre de libplacebo : léger et propre. Vitesse : sans coût."},
    Entry{"EWA Lanczos: sharper edges when the picture is enlarged. Speed: a few % of card time in 4K.",
          "EWA Lanczos : des bords plus nets quand l'image est agrandie. Vitesse : quelques % du temps de la "
          "carte en 4K."},
    Entry{"EWA Lanczos sharp: sharper still, with a slight risk of halos. Speed: a few % of card time in 4K.",
          "EWA Lanczos net : plus net encore, avec un léger risque de halos. Vitesse : quelques % du temps "
          "de la carte en 4K."},
    Entry{"How the picture is stretched to the window. Recommended: the standard one.",
          "Comment l'image est étirée à la fenêtre. Recommandé : le standard."},
    Entry{"Standard##scaler", "Standard##scaler"},
    Entry{"Sharp##scaler", "Net##scaler"},
    Entry{"Sharpest##scaler", "Très net##scaler"},
    Entry{"On when the display says it is an OLED, off otherwise.",
          "Activé quand l'écran se dit OLED, désactivé sinon."},
    Entry{"Always on, for an OLED the player does not recognize.",
          "Toujours activé, pour un OLED que le lecteur ne reconnaît pas."},
    Entry{"Blacks as in the video.", "Les noirs tels que dans la vidéo."},
    Entry{"On an OLED, near-black areas become truly black: deeper blacks, no grey glow. The very darkest "
          "details can merge into black. Recommended: Auto.",
          "Sur un OLED, les zones presque noires deviennent vraiment noires : des noirs plus profonds, sans "
          "voile gris. Les détails les plus sombres peuvent se fondre dans le noir. Recommandé : Auto."},
    Entry{"upscaling is off", "l'agrandissement est désactivé"},
    Entry{"stabilization is off", "la stabilisation est désactivée"},
    Entry{"the video is not shrunk", "la vidéo n'est pas réduite"},
    Entry{"the display is not an OLED", "l'écran n'est pas un OLED"},
    Entry{"the display has no VRR", "l'écran n'a pas de VRR"},
    Entry{"RIFE with Keep poses only", "RIFE avec « Poses fixes » seulement"},
    Entry{"Bright", "Lumineux"},
    Entry{"the graphics card changes", "la carte graphique change"},
    Entry{"Vulkan engines are built again with the new precision",
          "les moteurs Vulkan se reconstruisent avec la nouvelle précision"},
    Entry{"experimental settings change", "les réglages expérimentaux changent"},
    Entry{" ; the player restarts on this video, at the same spot",
          " ; le lecteur se relance sur cette vidéo, au même endroit"},
    Entry{"Engine and calibration", "Moteur et calibration"},
    Entry{"Anime4K: SDR sources only; an HDR source is upscaled by the display.",
          "Anime4K : sources SDR seulement ; une source HDR est agrandie par l'affichage."},
    Entry{"Output: {} (×2).", "Sortie : {} (×2)."},
    Entry{"Output: {} (no upscaling).", "Sortie : {} (sans agrandissement)."},
    Entry{"Quality sums in full precision (FP32) instead of FP16, with the same weights. Against the "
          "exact model, AnimeJaNai then gives 78 to 82 dB, instead of 74 to 78: no difference shows, "
          "the rounding of a 10-bit screen alone is worth 71 dB. Speed: about twice the time per frame "
          "on an RTX 30 or later, three times on an RTX 20 (1080p to 4K, measured on an L4 and a T4, "
          "the chips of the RTX 4070 Ti and of the RTX 2080). Recommended: Balance.",
          "Qualité fait les sommes en pleine précision (FP32) au lieu de FP16, avec les mêmes poids. "
          "Face au modèle exact, AnimeJaNai donne alors 78 à 82 dB, au lieu de 74 à 78 : aucune "
          "différence ne se voit, l'arrondi d'un écran 10 bits vaut 71 dB à lui seul. Vitesse : "
          "environ le double de temps par image sur une RTX 30 ou plus récente, le triple sur une RTX "
          "20 (1080p vers 4K, mesuré sur une L4 et une T4, les puces de la RTX 4070 Ti et de la RTX "
          "2080). Recommandé : Équilibre."},
    Entry{"Restore line art", "Restaurer les traits"},
    Entry{"Videos sharper than the working resolution (a 1080p video with 720p work) get cleaner, firmer "
          "lines, redrawn by the upscaler. Off: such a video is shown as is, with its grain and textures, "
          "and the card rests. Speed: about 2× less work than upscaling such a video at full size. Quality "
          "impact: modest (cleaner lines, less grain). Recommended: on.",
          "Les vidéos plus fines que la résolution de travail (une vidéo 1080p pour un travail en 720p) "
          "gagnent des traits plus propres et plus fermes, redessinés par l'agrandissement. Désactivé : une "
          "telle vidéo s'affiche telle quelle, avec son grain et ses textures, et la carte se repose. "
          "Vitesse : environ 2× moins de travail que d'agrandir une telle vidéo à pleine taille. Impact sur "
          "la qualité : modeste (traits plus propres, moins de grain). Recommandé : activé."},
    Entry{"The size the upscaler works at, then doubles (720p gives 1440p). Higher keeps more detail but "
          "asks much more of the card: lower it first if the video stutters. Speed: 1080p costs about 2× "
          "720p. Quality impact: modest.",
          "La taille à laquelle l'agrandissement travaille, puis qu'il double (720p donne 1440p). Plus haut "
          "garde plus de détails mais demande beaucoup plus à la carte : à baisser en premier si la vidéo "
          "saccade. Vitesse : 1080p coûte environ 2× 720p. Impact sur la qualité : modeste."},
    Entry{
        "Without upscaling, the video is shrunk to this size for the whole chain, then enlarged by the "
        "display. For a card that does not hold stabilization or interpolation at the size of the video. "
        "Speed: 1080p costs about 2× 720p. Quality impact: the picture is less sharp. Recommended: Source.",
        "Sans agrandissement, la vidéo est réduite à cette taille pour toute la chaîne, puis agrandie par "
        "l'affichage. Pour une carte qui ne tient pas la stabilisation ou l'interpolation à la taille de la "
        "vidéo. Vitesse : 1080p coûte environ 2× 720p. Impact sur la qualité : l'image est moins nette. "
        "Recommandé : Source."},
    Entry{"Makes lines crisper after upscaling, without halos. Too high makes the picture look harsh. Speed: "
          "imperceptible cost. Recommended: 0 %, to taste.",
          "Rend les traits plus nets après l'agrandissement, sans halos. Trop haut, l'image devient dure. "
          "Vitesse : coût imperceptible. Recommandé : 0 %, selon le goût."},
    Entry{"For AV1 sources that carry film grain: the grain is always removed before upscaling and "
          "interpolation, "
          "then drawn again on the displayed picture at this strength. 0 %: no grain; 100 %: the grain the "
          "encoder "
          "meant. Other sources are not affected. Speed: 144 frames per second in motion instead of 158 "
          "without "
          "grain, 95th percentile from 6.3 to 12.2 ms (SPAN, stabilization, RIFE and grade, RTX 4070 Ti): "
          "the grain "
          "also makes the grade run on every displayed frame. Recommended: 100 %.",
          "Pour les sources AV1 qui portent un grain de synthèse : le grain est toujours retiré avant "
          "l'agrandissement et l'interpolation, puis redessiné sur l'image affichée à cette intensité. 0 % : "
          "aucun "
          "grain ; 100 % : celui voulu par l'encodeur. Les autres sources ne changent pas. Vitesse : 144 "
          "images par "
          "seconde en mouvement au lieu de 158 sans grain, 95e centile de 6,3 à 12,2 ms (SPAN, "
          "stabilisation, RIFE "
          "et étalonnage, RTX 4070 Ti) : le grain fait aussi passer l'étalonnage sur chaque image affichée. "
          "Recommandé : 100 "
          "%."},
    Entry{"Filter and precision", "Filtre et précision"},
    Entry{"How the video is shrunk to the working resolution. Hermite keeps lines clean, with no halos; "
          "Spline36 keeps a little more detail. Quality impact: minor. Recommended: Hermite.",
          "La façon de réduire la vidéo à la résolution de travail. Hermite garde des traits propres, sans "
          "halos ; Spline36 garde un peu plus de détails. Impact sur la qualité : mineur. Recommandé : "
          "Hermite."},
    Entry{"HDR", "HDR"},
    Entry{"Now: HDR10.", "En ce moment : HDR10."},
    Entry{"System HDR during playback", "HDR du système pendant la lecture"},
    Entry{
        "Turns on HDR for the display of the window when a video starts, and puts it back as it was when the "
        "video ends, when the window moves to another display, and at the next start after a crash. Only "
        "that display changes. Recommended: on if the desktop stays in SDR, off otherwise.",
        "Allume le HDR de l'écran de la fenêtre quand une vidéo commence, et le rend tel qu'il était à la "
        "fin de la vidéo, quand la fenêtre passe sur un autre écran, et au lancement suivant après un "
        "plantage. Seul cet écran change. Recommandé : activé si le bureau reste en SDR, désactivé sinon."},
    Entry{"Needs KDE Plasma 6 or GNOME 48, on Wayland.", "Demande KDE Plasma 6 ou GNOME 48, sous Wayland."},
    Entry{"HDR is off above.", "Le HDR est désactivé ci-dessus."},
    Entry{"Now: SDR.", "En ce moment : SDR."},
    Entry{"Color intensity. Recommended: 100 %.", "L'intensité des couleurs. Recommandé : 100 %."},
    Entry{"Gap between dark and bright areas. Recommended: 100 %.",
          "L'écart entre les zones sombres et claires. Recommandé : 100 %."},
    Entry{"Makes dark scenes deeper and richer, less so in episodes that are dark throughout. Lower it if "
          "shadows lose detail. Recommended: 0.50.",
          "Rend les scènes sombres plus profondes et plus riches, moins dans les épisodes sombres de bout en "
          "bout. À baisser si les ombres perdent des détails. Recommandé : 0,50."},
    Entry{"LUT contrast", "Contraste des LUT"},
    Entry{"More or less contrast than the reference look. Higher makes colors punchier; lower is softer and "
          "closer to the source. 0: the reference look; −100: removed; 100: doubled. Recommended: 0.",
          "Plus ou moins de contraste que le rendu de référence. Plus haut, les couleurs claquent davantage "
          "; plus bas, l'image est plus douce et plus proche de la source. 0 : le rendu de référence ; −100 "
          ": aucun ; 100 : doublé. Recommandé : 0."},
    Entry{"LUT highlights", "Éclats des LUT"},
    Entry{"How much lights, sparks and skies shine. Higher makes them brighter; lower stays closer to the "
          "source. 0: the reference look; −100: removed; 100: doubled. Recommended: 0.",
          "À quel point les lumières, les étincelles et les ciels brillent. Plus haut, ils éclatent "
          "davantage ; plus bas, ils restent proches de la source. 0 : le rendu de référence ; −100 : "
          "aucun ; 100 : doublés. Recommandé : 0."},
    Entry{"Defaults##couleurs", "Par défaut##couleurs"},
    Entry{"Reset the colors", "Remettre les couleurs"},
    Entry{"Reset the brightness", "Remettre la luminosité"},
    Entry{"Reset the LUTs", "Remettre les LUT"},
    Entry{"For an HDR output (Video > General).", "Pour une sortie HDR (Vidéo > Général)."},
    Entry{"Image", "Image"},
    Entry{"LUT", "LUT"},
    Entry{"Defaults##lut", "Par défaut##lut"},
    Entry{"Brightness", "Luminosité"},
    Entry{"Auto ({} nits)", "Auto ({} nits)"},
    Entry{"{} nits", "{} nits"},
    Entry{"How bright the brightest lights get. Auto reads it from the display; set it by hand if highlights "
          "look clipped or dull. Recommended: auto.",
          "La luminosité des lumières les plus vives. Auto la lit sur l'écran ; à régler à la main si les "
          "éclats paraissent écrêtés ou ternes. Recommandé : auto."},
    Entry{"How bright the brightest lights get, in content nits: KDE shows them brighter (× its SDR "
          "brightness / 203). Auto reads it from the display; set it by hand if highlights look clipped or "
          "dull. Recommended: auto.",
          "La luminosité des lumières les plus vives, en nits du contenu : KDE les montre plus lumineuses (× "
          "sa luminosité SDR / 203). Auto la lit sur l'écran ; à régler à la main si les éclats paraissent "
          "écrêtés ou ternes. Recommandé : auto."},
    Entry{"How bright white surfaces and skin are, in % of the display peak. The purest whites, those of "
          "lights, go up to half more. 40 % keeps colours dense. Higher is brighter but paler, and the "
          "brightest highlights clip at the peak. Lower makes the picture calmer, and spares OLED panels "
          "that dim large bright areas, but never goes below SDR white. Recommended: 40 %.",
          "La luminosité des surfaces blanches et de la peau, en % du pic de l'écran. Les blancs les plus "
          "purs, ceux des lumières, montent jusqu'à moitié plus. 40 % garde des couleurs denses. Plus haut, "
          "l'image est plus claire mais plus pâle, et les éclats les plus vifs s'écrêtent au pic. Plus bas, "
          "l'image est plus calme et ménage les OLED qui baissent les grandes zones claires, sans jamais "
          "passer sous le blanc SDR. Recommandé : 40 %."},
    Entry{"Calm", "Calme"},
    Entry{
        "Dims the whole picture during flashing that could trigger seizures (more than three flashes a "
        "second, red flashes, long flashing sequences), from just before it starts once the analysis ahead "
        "has reached that spot. Right after opening or a jump, it dims from the first flashes it sees and "
        "does not yet spot red flashes. SDR and HDR output. Recommended: on.",
        "Atténue toute l'image pendant les flashs qui pourraient déclencher une crise (plus de trois flashs "
        "par seconde, flashs rouges, longues séquences), dès juste avant qu'ils commencent une fois que "
        "l'analyse en avance a atteint cet endroit. Juste après l'ouverture ou un saut, elle atténue dès "
        "les premiers flashs vus et ne repère pas encore les flashs rouges. Sortie SDR comme HDR. "
        "Recommandé : activé."},
    Entry{"Makes lights, sparks and magic shine above the picture's white, up to the display peak. "
          "Experimental: skin and white areas are still often mistaken for lights and brightened. "
          "Recommended: off.",
          "Fait briller les lumières, les étincelles et la magie au-dessus du blanc de l'image, jusqu'au pic "
          "de l'écran. Expérimental : la peau et les zones blanches sont encore souvent prises pour des "
          "lumières et éclaircies. Recommandé : désactivé."},
    Entry{"Defaults##hdr", "Par défaut##hdr"},
    Entry{"The card that plays the video. Recommended: Automatic.",
          "La carte qui lit la vidéo. Recommandé : Automatique."},
    Entry{"Backend", "Moteur de calcul"},
    Entry{"This graphics card can play with CUDA, faster than Vulkan: Video > General > Backend.",
          "Cette carte graphique peut jouer avec CUDA, plus rapide que Vulkan : Vidéo > Général > Moteur de "
          "calcul."},
    Entry{"What runs upscaling and interpolation. CUDA runs our own kernels on NVIDIA RTX cards, the "
          "fastest there, with nothing to build. Vulkan works on every graphics card. Recommended: CUDA on "
          "NVIDIA RTX, Vulkan elsewhere.",
          "Ce qui fait tourner l'agrandissement et l'interpolation. CUDA fait tourner nos propres noyaux "
          "sur les cartes NVIDIA RTX, le plus rapide là, sans rien à construire. Vulkan marche sur toutes "
          "les cartes graphiques. Recommandé : CUDA sur NVIDIA RTX, Vulkan ailleurs."},
    Entry{"Prepares these engines again.", "Prépare de nouveau ces moteurs."},
    Entry{"In-between frames keep finer lines: the picture is moved with a sharper filter (Catmull-Rom). "
          "Speed: slight cost. Quality impact: minor gain. Recommended: on. RIFE only.",
          "Les images intermédiaires gardent des traits plus fins : l'image est déplacée avec un filtre plus "
          "net (Catmull-Rom). Vitesse : léger coût. Impact sur la qualité : gain mineur. Recommandé : "
          "activé. RIFE seulement."},
    Entry{"720p", "720p"},
    Entry{"Beyond ×2, a calm pair takes one RIFE pass at the middle and the other in-between frames follow "
          "its motion: about 0.3 dB less on average, 8 dB on the worst frame measured, for one pass instead "
          "of one per frame (4.2 ms each at 1080p on an RTX 4070 Ti).",
          "Au-delà de ×2, une paire calme prend une seule passe de RIFE au milieu et les autres images "
          "intermédiaires suivent son mouvement : environ 0,3 dB de moins en moyenne, 8 dB sur la pire image "
          "mesurée, pour une passe au lieu d'une par image (4,2 ms chacune en 1080p sur une RTX 4070 Ti)."},
    Entry{"The finest in-between frames, with the cleanest lines on large motion. Very heavy, meant for "
          "strong graphics cards: on a mid-range card it may not keep up in real time (a message says so), "
          "where DistilDRBA does.",
          "Les images intermédiaires les plus fines, aux traits les plus propres sur les grands "
          "mouvements. Très lourd, pensé pour les cartes graphiques puissantes : sur une carte de milieu de "
          "gamme, il peut ne pas tenir le temps réel (un message le dit), là où DistilDRBA tient."},
    Entry{"How many frames the export makes for each source frame: ×2 doubles the frame rate. Export "
          "skips no frame: a moving pair costs one pass per created frame. Recommended: ×3 (72 fps from 24).",
          "Combien d'images l'export fabrique pour chaque image de la source : ×2 double la cadence. "
          "L'export ne saute aucune image : une paire qui bouge coûte une passe par image créée. Recommandé "
          ": ×3 (72 FPS depuis 24)."},
    Entry{"Trials", "Essais"},
    Entry{"Quality preset", "Préréglage de qualité"},
    Entry{"Level", "Niveau"},
    Entry{"Auto: sharper picture", "Auto : image plus nette"},
    Entry{"Auto: smoother motion", "Auto : mouvement plus fluide"},
    Entry{
        "Sets upscaling and interpolation together, from Economy (light) to Quality. Ultra is like Quality "
        "for anime, with a higher budget for faster videos. Auto picks the level of this machine. Changing "
        "a setting by hand switches to Custom. Recommended: Auto.",
        "Règle ensemble l'agrandissement et l'interpolation, d'Économe (léger) à Qualité. Ultra donne la "
        "même chose que Qualité sur un anime, avec plus de marge pour les vidéos plus rapides. Auto prend le "
        "niveau de cette machine. Changer un réglage à la main passe en Personnalisé. Recommandé : Auto."},
    Entry{"On screen", "À l'écran"},
    Entry{"Show FPS", "Afficher les FPS"},
    Entry{"The frame rate on screen, top left. {} shows every statistic. Recommended: off.",
          "La cadence à l'écran, en haut à gauche. {} montre toutes les statistiques. Recommandé : "
          "désactivé."},
    Entry{"The frame rate on screen, top left. Recommended: off.",
          "La cadence à l'écran, en haut à gauche. Recommandé : désactivé."},
    Entry{"Size of the menus, the playback bar and the statistics. Automatic follows the scale of the "
          "desktop, and enlarges a "
          "large screen left at 100 % (1440p and up) on Linux. A small window keeps it smaller. Recommended: "
          "Automatic.",
          "Taille des menus, de la barre de lecture et des statistiques. Automatique suit l'échelle du "
          "bureau, et agrandit un "
          "grand écran laissé à 100 % (1440p et plus) sous Linux. Une petite fenêtre la garde plus petite. "
          "Recommandé : automatique."},
    Entry{"Plays the next episode of the folder at the end, and stops after the last one of the series. "
          "N: next file, Shift+N: previous, O: skip credits. Recommended: on.",
          "Lit l'épisode suivant du dossier à la fin, et s'arrête après le dernier de la série. "
          "N : fichier suivant, Maj+N : précédent, O : passer le générique. Recommandé : activé."},
    Entry{"Every setting goes back to its default, except the interface language. Your anime list accounts "
          "stay connected.",
          "Chaque réglage revient à sa valeur par défaut, sauf la langue de l'interface. Vos comptes de "
          "listes d'anime restent connectés."},
    Entry{"Each pair judged a held drawing (blue) or a scene cut (red) tints the screen for a moment "
          "and goes to kirari.log, to check what the player detects. This session only. Recommended: "
          "off.",
          "Chaque paire jugée dessin tenu (bleu) ou changement de plan (rouge) teinte l'écran un "
          "instant et va dans kirari.log, pour vérifier ce que le lecteur détecte. Pour cette séance "
          "seulement. Recommandé : désactivé."},
    Entry{"Smooths visible steps in skies and dark gradients. Speed: minor cost. Quality impact: minor; can "
          "soften fine grain. Recommended: off.",
          "Lisse les marches visibles dans les ciels et les dégradés sombres. Vitesse : coût mineur. Impact "
          "sur la qualité : mineur ; peut adoucir un grain fin. Recommandé : désactivé."},
    Entry{
        "Leaves out the black bars that are part of the video, so that the picture fills more of an "
        "ultrawide "
        "screen or of the window. No change where the screen itself needs bars. The export keeps them. "
        "Speed: "
        "no cost. Recommended: off.",
        "Retire les bandes noires qui font partie de la vidéo, pour que l'image remplisse mieux un écran "
        "ultra-large ou la fenêtre. Aucun changement là où l'écran a lui-même besoin de bandes. L'export les "
        "garde. Vitesse : sans coût. Recommandé : désactivé."},
    Entry{"On an OLED display, the bar fades after 20 s of pause. Recommended: on.",
          "Sur un écran OLED, la barre s'efface après 20 s de pause. Recommandé : activé."},
    Entry{
        "On an OLED with VRR, keeps the refresh rate constant so dark scenes stop flickering. Costs a little "
        "card work. Speed: one more composition per refresh. Recommended: off; on if dark scenes flicker.",
        "Sur un OLED avec VRR, garde une fréquence constante pour que les scènes sombres ne scintillent "
        "plus. Coûte un peu de travail à la carte. Vitesse : une composition de plus par rafraîchissement. "
        "Recommandé : désactivé ; activé si les scènes sombres scintillent."},
    Entry{"Picked when a file opens. Change the current track from the bar.",
          "Choisies à l'ouverture d'un fichier. La piste en cours se change depuis la barre."},
    Entry{"Scales all subtitle text. Recommended: 100 %.",
          "Agrandit tout le texte des sous-titres. Recommandé : 100 %."},
    Entry{"Shifts the subtitles in time when they come too early or too late. Positive: subtitles "
          "later. Keys z and x: 100 ms. Ctrl+click to type a value (up to ±30,000 ms). This session "
          "only. Recommended: 0 ms.",
          "Décale les sous-titres quand ils arrivent trop tôt ou trop tard. Positif : sous-titres plus "
          "tard. Touches z et x : 100 ms. Ctrl+clic pour saisir une valeur (jusqu'à ±30 000 ms). Pour "
          "cette séance seulement. Recommandé : 0 ms."},
    Entry{"Sync to the audio", "Caler sur l'audio"},
    Entry{"Syncing to the audio…", "Calage sur l'audio…"},
    Entry{"Listens to the whole episode and sets the delay where the subtitle lines meet the speech, like "
          "ffsubsync. For a subtitle file next to the video or dropped on it. Takes up to a minute, the disk "
          "left to the video; closing "
          "the menu stops it. A constant shift only: subtitles made for another frame rate stay off.",
          "Écoute tout l'épisode et pose le décalage là où les répliques rencontrent la parole, comme "
          "ffsubsync. Pour un fichier de sous-titres à côté de la vidéo ou glissé dessus. Jusqu'à une "
          "minute, le disque laissé à la vidéo ; "
          "fermer le menu l'arrête. Un décalage constant seulement : des sous-titres faits pour "
          "une autre cadence restent faux."},
    Entry{
        "Sync to the audio: pick a subtitle file next to the video, or drop one on it.",
        "Caler sur l'audio : choisir un fichier de sous-titres à côté de la vidéo, ou en glisser un dessus."},
    Entry{"Delay set to {} ms from the speech. Undo puts the previous one back.",
          "Décalage posé à {} ms d'après la parole. Annuler remet le précédent."},
    Entry{"These subtitles and the speech don't match clearly: the delay is unchanged.",
          "Ces sous-titres et la parole ne s'accordent pas nettement : le décalage ne change pas."},
    Entry{"Subtitle settings…", "Réglages des sous-titres…"},
    Entry{"Add a file…", "Ajouter un fichier…"},
    Entry{"Add from a link…", "Ajouter depuis un lien…"},
    Entry{"Address of the subtitle file", "Adresse du fichier de sous-titres"},
    Entry{"Add", "Ajouter"},
    Entry{"The link must start with https://", "Le lien doit commencer par https://"},
    Entry{"Placement", "Placement"},
    Entry{"Position", "Position"},
    Entry{"Lower", "Plus bas"},
    Entry{"Higher", "Plus haut"},
    Entry{"Moves the dialogue at the bottom of the picture, in percent of its height. Lower stops at the "
          "edge of the picture. Lines the file places elsewhere, like signs, do not move. Recommended: 0 %, "
          "the place the file gives.",
          "Déplace les répliques du bas de l'image, en pourcentage de sa hauteur. Vers le bas, elles "
          "s'arrêtent au bord de l'image. Les lignes que le fichier place ailleurs, comme les panneaux, ne "
          "bougent pas. Recommandé : 0 %, la place que donne le fichier."},
    Entry{"Reset the placement", "Remettre le placement"},
    Entry{"Defaults##placement", "Par défaut##placement"},
    Entry{"Defaults##style", "Par défaut##style"},
    Entry{"Original", "Originale"},
    Entry{"Picture chain", "Chaîne d'image"},
    Entry{"Style", "Style"},
    Entry{"Reset the style", "Remettre le style"},
    Entry{"Apply to", "Appliquer à"},
    Entry{"Plain text", "Texte simple"},
    Entry{"All dialogue", "Tous les dialogues"},
    Entry{"SRT, WebVTT and other tracks that come without a look of their own.",
          "Les pistes SRT, WebVTT et autres, qui arrivent sans allure à elles."},
    Entry{"The dialogue of styled (ASS) tracks too: font, colours, outline and shadow. Their sizes, italics "
          "and signs stay as their author made them.",
          "Les dialogues des pistes stylées (ASS) aussi : police, couleurs, contour et ombre. Leurs tailles, "
          "italiques et panneaux restent comme leur auteur les a faits."},
    Entry{"The subtitles that take the style below. Recommended: plain text, which keeps the work of fansub "
          "authors.",
          "Les sous-titres qui prennent le style ci-dessous. Recommandé : texte simple, qui garde le travail "
          "des équipes de fansub."},
    Entry{
        "This track is styled (ASS) and keeps its own look. Choose \"All dialogue\" to change it.",
        "Cette piste est stylée (ASS) et garde son allure. Choisir « Tous les dialogues » pour la changer."},
    Entry{"Font", "Police"},
    Entry{"Any font installed on this computer. Letters it lacks come from another one. Recommended: Gandhi "
          "Sans, easy to read in subtitles and shipped with the player.",
          "N'importe quelle police installée sur cet ordinateur. Les lettres qui lui manquent viennent d'une "
          "autre. Recommandé : Gandhi Sans, lisible en sous-titres et livrée avec le lecteur."},
    Entry{"Bold", "Gras"},
    Entry{"Heavier letters, easier to read on a moving picture. Styled (ASS) lines keep their own weight. "
          "Recommended: on.",
          "Des lettres plus épaisses, plus lisibles sur une image qui bouge. Les lignes stylées (ASS) "
          "gardent leur graisse. Recommandé : activé."},
    Entry{"Text colour", "Couleur"},
    Entry{"Colour of the letters. Words the file colours itself keep their colour. Recommended: white.",
          "Couleur des lettres. Les mots que le fichier colore lui-même gardent leur couleur. Recommandé : "
          "blanc."},
    Entry{"Outlined letters with a shadow, as on streaming sites.",
          "Lettres contournées, avec une ombre, comme sur les plateformes de streaming."},
    Entry{"Letters on a dark band: easier to read on bright, busy pictures.",
          "Lettres sur un bandeau sombre : plus lisibles sur une image claire et chargée."},
    Entry{"What sets the letters apart from the picture. Recommended: outline.",
          "Ce qui détache les lettres de l'image. Recommandé : contour."},
    Entry{"The box replaces the outline and the shadow.", "Le bandeau remplace le contour et l'ombre."},
    Entry{"Outline colour", "Contour"},
    Entry{"Colour of the line around the letters. Recommended: black.",
          "Couleur du trait autour des lettres. Recommandé : noir."},
    Entry{"Outline width", "Épaisseur"},
    Entry{"Width of the line around the letters. 0 %: no outline. Recommended: 100 %.",
          "Épaisseur du trait autour des lettres. 0 % : aucun contour. Recommandé : 100 %."},
    Entry{"Shadow", "Ombre"},
    Entry{"How far the shadow falls from the letters. 0 %: no shadow. Recommended: 100 %.",
          "Distance de l'ombre aux lettres. 0 % : aucune ombre. Recommandé : 100 %."},
    Entry{"Interface font", "Police de l'interface"},
    Entry{"Font of the menus and the playback bar, among those installed on this computer. "
          "Recommended: the theme's, shipped with the player.",
          "Police des menus et de la barre de lecture, parmi celles installées sur cet ordinateur. "
          "Recommandé : celle du thème, livrée avec le lecteur."},
    Entry{"Search a font", "Chercher une police"},
    Entry{"Reading the installed fonts…", "Lecture des polices installées…"},
    Entry{"No font with this name", "Aucune police de ce nom"},
    Entry{"{} (not found)", "{} (introuvable)"},
    Entry{"Outline", "Contour"},
    Entry{"Move up", "Monter"},
    Entry{"Move down", "Descendre"},
    Entry{"Tries this choice before the one above it.", "Essaie ce choix avant celui du dessus."},
    Entry{"Tries this choice after the one below it.", "Essaie ce choix après celui du dessous."},
    Entry{"Box", "Bandeau"},
    Entry{"Text style", "Allure"},
    Entry{"the engine changes to {} (prepared the first time for each model and size)",
          "le moteur passe à {} (préparé la première fois pour chaque modèle et chaque taille)"},
    Entry{"Apply (restarts the player)", "Appliquer (relance le lecteur)"},
    Entry{"Apply (reloads the video)", "Appliquer (recharge la vidéo)"},
    Entry{"Positive delays the sound. Kept for this output device. Ctrl+click to type a value (up to ±5,000 "
          "ms). Recommended: 0.",
          "Positif : le son plus tard. Gardé pour cet appareil de sortie. Ctrl+clic pour taper une valeur "
          "(jusqu'à ±5 000 ms). Recommandé : 0."},
    Entry{"On a fixed-rate display, every frame lasts the same time: no regular judder. Playback speed "
          "changes by at most 0.125 %, and sound follows inaudibly. Recommended: on.",
          "Sur un écran à fréquence fixe, chaque image dure le même temps : pas de saccade régulière. La "
          "vitesse de lecture change de 0,125 % au plus, et le son suit sans que ça s'entende. Recommandé : "
          "activé."},
    Entry{"The time between choosing a frame and seeing it. Set it if the picture seems early or late. "
          "Recommended: estimated (0).",
          "Le temps entre le choix d'une image et son affichage. À régler si l'image semble en avance ou en "
          "retard. Recommandé : estimée (0)."},
    Entry{"Interface", "Interface"},
};

}  // namespace

std::span<const Entry> french_menu() {
  return kMenuTexts;
}

}  // namespace kirari::app::play::i18n
