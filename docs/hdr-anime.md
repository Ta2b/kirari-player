# Méthode « HDR anime » (--hdr-anime) : les essais du méga plan

**Version stable :** les passages décrivant une carte de scène ou un guide par NVOF sont historiques. Le grade
HDR anime et ses lueurs locales, en lecture comme à l'export, restent disponibles indépendamment de NVOF.

La méthode garde les surfaces à un relèvement fixe et ne fait monter que les émetteurs
(`src/render/shaders/anime-hdr-anime/3-anime.hook`). Chaque étape ci-dessous est un essai en ligne de
commande ; sans son drapeau, rien ne change.

## Niveaux à l'écran (11/2026)

Ce que la chaîne complète rend sur une sortie HDR10 : la passe anime, la pile de LUT (`docs/luts.md`), puis
la dernière passe (`anime-hdr-black.hook`, réglée par `src/render/output_tune.h`).
`tests/unit/render/grade_chain_gpu_test.cpp` vérifie ces niveaux sur les LUT livrées.

- **Blanc des surfaces : là où la pile le porte, vers 70 % du pic.** La dernière passe applique la courbe de
  KWin sous laquelle la pile a été réglée à l'œil, de 10 000 nits vers le pic de l'écran. Les curseurs « LUT
  contrast intensity » et « LUT highlight intensity » déplacent ce blanc (de 483 à 818 nits et de 410 à 863
  nits sur un écran de 1 000 nits). Le réglage avancé « Blanc des surfaces » (30 à 100 %, 100 par défaut, clé
  `surface_level` de `play.toml` ; l'ancienne clé `surface_white` n'est plus lue) le baisse : la courbe est
  alors résolue pour rendre ce blanc, et les émetteurs repérés par la passe anime partent du niveau de la
  courbe à 100 %. Essai du 19 novembre 2026 à 60 % par défaut : tout le haut de l'image a baissé d'autant
  (×0,58 au-dessus de 450 nits, presque rien sous 60), corne et halo compris, plafonnés à 360 nits de
  contenu. Ces lueurs sont des blancs de la pile (code 255 de la source), pas des émetteurs repérés : le
  curseur les baisse comme un mur blanc. Le défaut est revenu à 100 %.
- **Éclats après la pile, jusqu'au pic de l'écran (A41-02).** La passe anime décide quels pixels sont des
  lumières et transmet leur gain dans l'alpha ; la dernière passe l'applique après la pile et la courbe, sous
  le pic de l'écran (`emitter_level`, `src/render/output_tune.h`). Avant, la pile et la courbe divisaient leur
  écart sur les surfaces par deux (un émetteur à 804 nits pour des surfaces à 690). Leur niveau ne dépend ni
  de la scène ni des curseurs de la pile.
- **Luminosité stable d'un plan à l'autre en HDR (Tatoub, 11/11/2026, essai de la rc.4).** Les surfaces
  gardent le relèvement fixe : plus d'exposition par plan (jusqu'à ±19 %, que la pile double à peu près),
  qui faisait sauter un même décor entre un gros plan sombre et un plan large clair. Plus de limiteur de
  scène : la marge des éclats ne tombe plus à la moitié du pic dans une scène claire, la dalle limite
  elle-même. Les deux se déclenchaient bien plus souvent depuis que les coupes de l'animation tenue sont
  trouvées (#676). La sortie SDR garde sa marge des éclats par plan (`steady_hdr`, `render/grade_params.h`). Restent
  adaptatifs : les lumières décidées zone par zone, et les noirs profonds selon la série. Piste si une scène
  paraît trop sombre ou trop claire : une exposition par décor (une suite de plans du même lieu), glissée
  lentement d'un décor à l'autre.
- **Exposition par plan retirée aussi en SDR (Tatoub, 12/11/2026, audit C41-01).** En sortie SDR, la courbe
  vers le SDR ramenait le blanc des surfaces (`tm_white`) avec l'exposition du plan et l'annulait : elle ne
  changeait rien. Plutôt que de la rendre visible (les mêmes sauts qu'en HDR), elle est retirée partout. Les
  surfaces gardent le relèvement fixe (`kAnimeLift`, 1,15) ; la marge des éclats (`tm_top`) suit toujours le
  plan.
- **MaxFALL annoncé** : le blanc des surfaces réellement rendu (une image toute blanche), ou la moyenne
  plein écran du contrat d'écran quand il la connaît.
- **Noirs (décision 17 du 09/11/2026).** Le noir pur reste un vrai noir : 0 sous RVB 4. Au-dessus, la LUT de
  base rendait presque noir tout ce qui était sous RVB 16 ; l'image suit un pied plus doux (pente 1,3 en log
  au lieu de 2), et la pile reprend toute sa part entre RVB 32 et RVB 48.
- **Sans pile** (fichier `.cube` illisible, ou les premières images avant sa lecture) : la dernière passe ne
  compresse pas une image que la pile n'a pas montée (A41-04). Le blanc reste à 233 nits au lieu de 119.

La 0.11.0-rc.1 et la rc.2 posaient le blanc des surfaces à la moitié du pic et appliquaient les éclats après
la pile (décision 16 du 09/11/2026). Sous ce rendu, la dernière passe ramenait le blanc à sa cible quelle que
soit la pile : les deux curseurs ne changeaient plus les surfaces claires, et les éclats perdaient leur
« peps ». Tatoub a demandé le 11/11/2026 de revenir au blanc et aux éclats d'avant, en gardant les noirs.

Mesuré sous lavapipe sur les shaders du lecteur (`kirari_render_tests "[.mesure]"`), source SDR au gamma 2,4,
écran de 1 000 nits, nits affichés :

| Code RVB 8 bits | 0.10 | rc.1 et rc.2 | Maintenant |
|---|---|---|---|
| 4 | 0 | 0 | 0 |
| 8 | 0,015 | 0,016 | 0,016 |
| 16 | 0,022 | 0,137 | 0,137 |
| 24 | 0,158 | 0,484 | 0,484 |
| 32 | 0,74 | 1,18 | 1,18 |
| 48 | 3,97 | 3,97 | 3,98 |
| 128 | 44,0 | 43,6 | 43,9 |
| 160 | 106 | 102 | 105 |
| 192 | 305 | 258 | 308 |
| 224 | 538 | 403 | 538 |
| 255 (blanc d'une surface) | 690 | 496 | 690 |
| Émetteur blanc, Éclats 50 % | | | 699 |
| Émetteur blanc, Éclats 100 %, toute scène | 793 | 690 | 860 |
| Émetteur blanc, Éclats 200 %, toute scène | 899 | 975 | 997 |

Avant les éclats après la pile (rc.4 et rc.5), l'émetteur sortait à 804 nits (Éclats 100 %) et 899 (200 %) en
scène sombre, moins en scène claire. Sur un écran de 400 nits : surfaces à 320, émetteur à 381 (Éclats 100 %).

Blanc des surfaces selon le pic : 320 nits à 400, 690 à 1 000, 1 304 à 2 000 (rc.1 et rc.2 : 278, 496, 992).

### Pistes ouvertes (décisions de Tatoub du 11/11/2026)

- **Scènes très claires sur OLED** : le lecteur laisse la dalle baisser l'image (son limiteur plein écran).
  Si une scène très claire (ciel, neige) fait « respirer » l'image sur l'OLED de Tatoub, la piste est que le
  lecteur baisse lui-même les surfaces seules, en gardant les éclats au pic et les tons moyens, à la coupe de
  plan. Rien n'est fait avant ce constat à l'œil.
- **Rendu universel** : le même rendu quel que soit le système et l'écran. La pile fondue en une seule LUT
  est écartée : l'audit A41-01 a mesuré qu'elle change l'image (18 codes PQ au pire, une couleur sur cinq à
  plus d'un code). La pile a maintenant 19 emplacements fixes : les curseurs ne changent que des intensités,
  sans refaire le hook, et l'image est la même octet pour octet. Restent : la passe de sortie allumée sur Mac (la pile y demande ~6 000 nits et
  macOS compresse à sa façon), et le temps de la passe du look mesuré sur la carte de Tatoub.

Ce que le cloud ne peut pas mesurer (la dalle, son limiteur, le compositeur) reste dans
`docs/audits/A-CONFIRMER.md`.

| Étape | Drapeau | Ce qui change | État |
| --- | --- | --- | --- |
| A1 | `--hdr-anime` | La carte des émetteurs, portes tirées des gains réels de `decide_grade` | fait |
| A2 | `--anime-shots` | Marge des éclats fixée par plan (pré-analyse, sortie SDR), posée à l'image de coupe, sans glissé (un changement à la coupe ne se voit pas ; `app/play/chain/plan/anime_shots.h`) | codé, à mesurer |
| A3 | `--anime-guided` | Carte locale lue par un sur-échantillonnage bilatéral joint guidé par le pixel : le halo ne déborde plus | codé, à mesurer |
| A4 | aucun | Visages : cascade LBP (lbpcascade_animeface), doublons, palette de peau par plan (`media/faces.h`, `media/face_cascade.h`) | branché derrière `face_skin`, éteint par défaut (« Peau des visages ») |
| A6 | aucun | Réseau des émetteurs : étiquettes (port numpy de A5), jeu de données, entraînement et export ONNX (`tools/grade/emitters/`) | scripts écrits, entraînement plus tard |
| A5 | aucun | Mesures d'émetteurs v2, référence CPU (`render/emitters.h`) : pixel, bloc, couronne ; néon admis | codé, juge et étiquettes |

## Les passes et leur coût (12/11)

Le grade tourne sur OUTPUT, à la taille de la fenêtre, pour chaque image affichée : avec RIFE ×2, deux fois par
source. Relevé sur la RTX 4070 Ti (fenêtre 1280×720, sortie HDR sous KWin, vrai noir, pile de quatre LUT) :
médiane 1,61 ms, p95 3,96 ms par image affichée. Sur lavapipe en 4K, la passe anime et le look pèsent chacun
environ 40 % du grade, la fin du grade 12 %, les cartes 1 %. Le journal de fin donne maintenant le temps de chaque
passe (« profil GPU · grade HDR · <passe> »).

Les passes, dans l'ordre : carte locale 1/8 et zone 1/32 (`anime-hdr-anime/1-local`, `2-area`), passe anime
(`3-anime`), look (`anime-hdr-look.hook`, passe de calcul en tuiles de 16 × 16), max local 8 × 8, puis une seule
passe finale pour le vrai noir, la compression vers l'écran et la sortie SDR (`anime-hdr-black.hook`). Ce qui a
changé, sans rien changer à l'image en sortie HDR (au bit près, à un trentième de code 10 bits près avec le vrai
noir) :

- vrai noir, compression et sortie SDR : trois passes pleine taille fondues en une ;
- sortie SDR : la mise en PQ de l'image SDR n'est plus une passe, `1-local` et `3-anime` la font à la lecture
  (l'image SDR gagne en précision : le tampon FP16 intermédiaire disparaît, écart moyen de 0,3 code 10 bits,
  plus proche de l'image exacte) ;
- passe anime : les quatre voisins du trait encré ne sont lus que pour une étincelle possible, la montée des
  émetteurs n'est calculée que sur un émetteur, la teinte de peau que là où une porte est ouverte ;
- look : la luminance du voisinage (3 × 3 points tous les 6 pixels) est décodée une fois par tuile en mémoire
  partagée, au lieu de neuf fois par pixel.

## Le look en une table (13/11, toujours pris depuis le 19/11)

Sans réglage depuis le 19/11 (choix de Tatoub : aucune perte visible, seulement du temps gagné) : le look passe
toujours par la table, et la pile LUT par LUT ne revient que si le GPU refuse la table (le journal le dit, « look :
table refusée par le GPU »). Les clés `look_table` et `look_one_table` d'un ancien `play.toml` sont ignorées : la
séance du 19/11 tournait encore sur la pile exacte (3,2 ms de look par image en 4K au lieu d'environ 0,4).
Mesuré sur une RTX 4070 Ti (13/11, rc.13, TensorRT, 4K HDR10 à 165 Hz, SPAN ×2 et RIFE ×8, pile de Tatoub) :
le grade passe de 8,5 à 1,9 ms par image (la passe du look de 7,6 à 1,55 ms), la lecture de 85 à 141 i/s ;
l'image, sans interpolation, reste à 52-53 dB de la pile LUT par LUT (0,14 code 10 bits en moyenne, 0,01 %
des pixels à plus de 4 codes). La pile entière
(ses 19 emplacements, le pied adouci et les domaines compris) est évaluée sur le GPU, par une passe de calcul,
aux 129³ nœuds d'une table rgba32f (34 Mo) ; le look la lit ensuite d'une seule lecture trilinéaire par pixel
au lieu de traverser la pile (`render/look_table.h`). La table est refaite au rendu qui suit un changement
d'intensité ou de LUT, sans relire de hook ; le voisinage de `--clean-looks` et les tuiles restent ceux du
hook. Éteint, le hook exact rend l'image au bit près ; il reste la référence des tests et des calculs en
double (`output_tune`, `sample_chain`). L'export suit le réglage (ses paramètres viennent de `grade_of`).
`--bake-looks` n'en dépend pas : il écrit toujours une LUT de 65 points composée sur le CPU, pour un autre
lecteur.

Écart à la pile LUT par LUT, sur le jeu de couleurs de A41-01 (48³ couleurs SDR relevées à 233 nits, en PQ),
mesuré sur lavapipe (`tests/unit/render/look_table_gpu_test.cpp`) : **7,5 codes PQ 10 bits au pire**, 99,9 %
sous 4, 99 % sous 2, **0,35 en moyenne** ; 4 % des couleurs à plus d'un code. Toute la chaîne (voisinage
compris) : 8,0 au pire, 0,34 en moyenne. Les plus grands écarts sont dans les bleus saturés, sur les
pliures que les bornes [0, 1] de chaque LUT font dans la pile. L'objectif d'un code au pire n'est pas tenu.
Ce qui a été essayé en simulation (numpy, même jeu) :

| Table | Au pire | 99,9 % | Moyen |
| --- | --- | --- | --- |
| 65 points, trilinéaire | 12,9 | 8,8 | 1,0 |
| 65 points, tétraédrique | 17,6 | 14,6 | 1,2 |
| 129 points, trilinéaire (retenue) | 7,5 | 4,1 | 0,31 |
| 129 points, tétraédrique | 6,0 | 4,7 | 0,37 |
| 129 points, courbe d'entrée log (k = 1) | 10,2 | 7,9 | 0,44 |
| 129 points, courbe d'entrée log (k = 4) | 24,8 | 17,0 | 0,65 |
| 161 / 193 points, trilinéaire | 6,0 / 4,7 | 2,5 / 2,5 | 0,16 / 0,13 |

Une courbe d'entrée qui resserre les sombres y gagne (sous le code 256 : 2,2 au pire à 129 points, 1,9 avec
k = 4), mais elle déplace les nœuds hors de la grille des LUT de 33 points : toute la pile y perd (24,8 au pire).
À 129 points, la grille de la première LUT tombe sur des nœuds, où elle est exacte. Le tétraédrique gagne un
peu sur le pire et perd sur le reste, en quatre lectures au lieu d'une lecture filtrée : la table reste
trilinéaire.

Temps sur lavapipe en 4K (l'ordre relatif seulement) : la passe du look passe de 503 à 240 ms avec le voisinage
(le défaut), de 262 à 76 ms sans. La construction de la table vaut 129³ ≈ 2,1 millions de traversées de la
pile, un quart d'image 4K, une seule fois.

## Le grade avant le warp (13/11, toujours pris depuis le 19/11)

Sans réglage depuis le 19/11 (choix de Tatoub) ; la clé `grade_before_warp` d'un ancien `play.toml` est ignorée.
Avec RIFE ou DistilDRBA en variante mouvement, chaque image source est gradée une fois avant que le warp n'en tire
les images intermédiaires : à ×7, un grade par source au lieu de sept, un par image affichée. Warp après SPAN,
c'est la sortie de SPAN, gradée sur place. Sans SPAN (le 19/11), c'est une copie de la source à la taille de
travail (`graded_copies_`, `upscale_start.cpp`) : RIFE estime toujours son mouvement sur la source non gradée, et
le grade tourne en 1080p au lieu de la 4K de l'écran. Pas de copie avec GMFSS, les calques, Smooth ou
TemporalFix, qui lisent les sources de travail : l'écran grade alors chaque image, comme avant.

L'étage d'agrandissement écrit le tenseur dans une image au protocole du ring, libplacebo la grade hors écran
avec les paramètres que l'écran applique à cet instant (son propre renderer et sa propre copie du grade,
`app/play/screen/placebo_source_grade.cpp`), et le backend la relit dans le même tenseur (`KernelOps::read_ring`,
`ring_load.comp`). Les images marquées gradées (`RingFrame::graded`) passent l'écran
sans grade ni débandage ; la netteté y reste, sur l'image agrandie par l'affichage, après le grade et en
valeurs PQ comme pour toute source HDR. Les lissages du grade suivent la cadence de la source : ils gardent leur durée en
secondes.

Le grade avant le warp ne tourne que pour une sortie HDR10, une source SDR, sans Anime4K (il agrandit la
source SDR avant le grade) ; ailleurs l'écran grade comme avant. La ligne de fin « grade avant le warp » dit
combien d'images sources ont été gradées et, pour celles laissées à l'écran, pourquoi ; une chaîne où il ne
peut pas tourner (GMFSS, calques, Smooth, TemporalFix) le dit à l'ouverture. Sous Vulkan, le backend lit l'image gradée sur le même appareil
(`ring_load.comp`) ; sous TensorRT, l'image est partagée avec CUDA comme les slots du ring et relue par
`read_rgba16` (`slice_kernels.cu`), aux mêmes sémaphores. Un refus de la relecture rend le grade à l'écran.
Ce qui change à l'image :

- une image intermédiaire mélange les grades de ses sources au lieu du grade de leur mélange ;
- un réglage changé en pause ne se voit qu'à l'image source suivante ; les paramètres du plan sont ceux de
  l'écran une image source plus tôt environ ;
- le tenseur fp16 de SPAN arrondit l'image gradée (un quart de code PQ 10 bits au pire) ;
- une paire dont une seule source a été gradée (au premier essai, après un refus) est laissée à l'écran.

Écart à l'image gradée à l'affichage, à mi-chemin d'une paire (t = 0,5), mesuré sur lavapipe sur 36 découpes
de 256 × 256 des plans de calibration (`tests/unit/render/grade_before_warp_test.cpp`, mesure `[.mesure]`,
découpes par `tools/grade/warp_stills.sh`), en codes PQ 10 bits :

| Mouvement | Au pire | 99,9 % | 99 % | Moyen | Sans grade, moyen |
| --- | --- | --- | --- | --- | --- |
| Panoramique (5,5 ; 2,25 px), flot juste | 57,5 | 20,0 | 7,7 | 0,72 | 0,13 |
| Zoom de 4 %, flot juste | 78,3 | 25,6 | 9,2 | 0,79 | 0,14 |
| Fantôme (flot nul, deux plans mêlés) | 179,7 | 150,9 | 107,2 | 27,1 | 22,1 |

« Sans grade » compare le mélange dans le gamma de la source au mélange en PQ, sans aucun grade : la part de
l'écart que tout grade en PQ donnerait. Quand le flot suit le mouvement, l'écart tient dans les contours (les
lectures bilinéaires du warp mêlent deux couleurs voisines) : moins d'un code en moyenne, 99 % des pixels sous
10 codes. Le passage local et les zones du grade, qui lisent un voisinage, en font l'essentiel. Là où le flot
échoue (fantôme, occlusions), le mélange de deux couleurs différentes change de teinte : 27 codes en moyenne
sur ces pixels, qui sont déjà un défaut de l'interpolation. Le réglage reste éteint jusqu'à ce que Tatoub juge
l'image à l'œil, sur une scène d'action en ×4 ou plus.

## Éclats sur les seuls effets (19/11, cartes NVIDIA, à mesurer)

Piste 6 du plan du flux optique NVIDIA : plus d'éclats sur les vrais effets (explosions, magie, éclairs),
aucun de perdu ailleurs. Aucun modèle nouveau : la carte de la scène (`kernels/spec/scene_flow.h`, flux NVOF
réduit par tuiles de 32 pixels en 1080p) dit, par tuile, décor, dessin, effet ou incertain. Un effet est
clair, change vite et est mal suivi par le flux.

Le but de départ était la marge des éclats sur les seuls effets, pas sur un ciel ni une feuille blanche.
L'essai du PC du 19/11 (9baf5c9c, Re:Zero à 16:20) l'a écarté : une bougie immobile sortait en décor, puis
en dessin (son contour net sur le noir), et le masque lui retirait 60 % de sa montée. Aucune classe de la
carte ne sépare une lumière d'une surface ; la marge reste donc entière partout (#967 pour le décor, puis pour les dessins).
La tache verte de la même image venait de la paire qui enjambait la coupe de 977,2 s : NVOF y voyait 243
tuiles d'effet. Une coupe ne donne plus de tuiles.

- **Le masque** (`render/effect_mask.h`) : par tuile, la marge entière, et la couche des effets sûrs sur
  la classe effet (`app/play/effect_book.h`, `effect_tiles_of`) ; une coupe le remet au neutre. Dilaté
  d'une tuile, lissé dans le temps (vers l'effet en 40 ms, hors de lui en 0,7 s), flouté en 3 × 3, lu en
  bilinéaire. Une paire tenue ou un fondu n'apprennent rien (un effet animé en deux ne retombe pas une
  paire sur deux).
- **Le grade** : un hook de plus sur OUTPUT, devant la passe anime (`render/effect_pass.h`), met le masque
  dans l'alpha. Il n'ajoute pas de passe : ses quelques lignes se fondent dans la couleur en attente
  (`PL_HOOK_SIG_COLOR`), que libplacebo rend de toute façon pour la passe anime. Une passe à part recopiait
  l'image entière, 0,41 ms en 4K sur une RTX 4070 Ti (passage 9 du 19/11) ; son coût, une lecture de la
  petite texture par pixel, compte maintenant dans la passe de sortie et non dans « grade HDR ».
  `3-anime.hook` (`fx_on`) multiplie la carte des émetteurs (lumière plus claire que son
  voisinage) par `mix(fx_rest, 1, masque)`. `fx_rest` vaut 0,4 : là où la part gardée tombe à 0, une lumière garde 40 % de sa
  montée. Les étincelles (une étoile, un reflet de 1 à 4 px) gardent la leur. Les surfaces ne bougent pas.
- **Plus haut sur les effets sûrs** (essai du PC du 19/11 sur main 5bc93d99 : l'effet se voyait, 2 % des
  pixels à plus de 10 % d'écart à 16:20, d'où la demande d'un effet plus marqué sur les vrais effets sans
  toucher au reste). Une seconde couche du masque (`EffectMask::sure`, lissée, dilatée et floutée comme la
  première) suit les seules tuiles de la classe effet. La passe du masque pose les deux couches dans une
  seule valeur (codes 0 à 127 sur 255 pour la part gardée, 127 à 255 pour l'effet sûr : « tout gardé,
  aucun effet » reste exact en 8 bits). Sur un effet sûr, la porte des lumières s'ouvre dès 30 % du blanc
  (pleine à 60 %, `fx_gate_lo`, `fx_gate_hi`) au lieu de 55 à 95 %, sur un écart à la zone de 0,02 à 0,15
  en PQ au lieu de 0,05 à 0,25 : une lueur de magie sous le blanc devient une lumière. La montée y commence
  plus bas (30 à 60 % du blanc au lieu de 50 à 100 %) et va une fois et demie plus haut (`fx_gain` 0,5). La
  peau reste exclue. Hors effet sûr, chaque pixel est celui d'avant, au code près
  (`grade_gpu_effects_test.cpp`).
- **Les lueurs vues dans l'image** (`fx_glow`, sur toutes les cartes, sans la carte de la scène) : la carte
  reconnaît un effet à ce qui change, et une lueur immobile n'y est jamais un effet (essai du PC sur
  9fff1e32 : la corne de Rem à 16:23 change de moins d'un code, le halo de 16:45 est une image fixe, la
  bougie de 16:19 est expliquée par un glissement ; aucun effet sûr, aucun gain). Un bloc qui domine
  nettement sa zone (0,20 PQ au-dessus du niveau de la zone, plein à 0,35) monte donc comme un effet sûr :
  porte plus basse, montée une fois et demie plus haute. Une lumière à peine plus claire que sa zone, le
  fond et la peau ne changent pas (`grade_gpu_effects_test.cpp`). L'export fait de même ;
  `--no-effect-highlights` l'éteint, à l'écran et à l'export. Mesure du PC le 19 novembre 2026 (captures PQ à 16:23 et
  16:45, avec et sans `--no-effect-highlights`) : aucun écart, car la corne et le halo étaient déjà au
  plafond de sortie sans la lueur (626 à 630 nits de contenu, écrêtés à plat), et les cheveux et le visage
  qu'ils éclairent à 450-520 nits. Le halo, grand, domine à peine sa zone (0,02 PQ en médiane) et la lueur
  ne s'y déclenche pas. Baisser le « Blanc des surfaces » ne les détache pas non plus (essai à 60 %, plus
  haut). Pour qu'elles ressortent, il faudra que la passe anime les reconnaisse comme émetteurs. **Chantier en
  pause depuis le 19 novembre 2026** (Tatoub) : la 0.13.0-rc.2 (publiée le 20 novembre) sort avec ce rendu. Reprise : rejouer la passe anime
  sur la source de 16:23 et 16:45 (pas sur les PQ de sortie), mesurer l'écart bloc-zone de la corne et du
  halo dans la source, puis reconnaître une lueur à sa forme (petit cœur blanc entouré d'un dégradé
  coloré) plutôt qu'à son seul écart à la zone. La vue `--effect-mask-view` ne peint que le masque de la
  carte, pas la lueur.
- **Les effets de la carte, éteints par défaut.** Dans **HDR → Avancé**, « Éclats guidés par la carte de la scène
  (essai) » active le masque pendant la lecture, comme `--effect-highlights` (avec `--debug`).
  « Renforcer les lueurs locales » agit sur les lueurs détectées dans l'image, en lecture et à l'export.
- **Sans carte** (AMD, Intel, NVOF refusé, sans `--effect-highlights` ou avec `--no-effect-highlights`), le masque revient lentement au neutre
  puis la passe s'ôte : le grade est celui d'aujourd'hui, au code près du lissage temporel de la passe de
  zone (`tests/unit/render/grade_gpu_effects_test.cpp`). Si le GPU refuse la passe du masque (aucun format
  échantillonnable pour sa texture), le journal le dit une fois et le grade reste celui d'aujourd'hui.
  Le grade avant le warp (`source_grade.h`) suit son propre masque, nourri pour chaque source gradée par la
  note de son époque qui se termine le plus près de la source, sans la dépasser
  (`EffectBook::for_source`, au plus 250 ms avant elle : au-delà, le masque revient au neutre). Une paire
  calculée en avance ne peut donc pas prêter sa lueur à une image antérieure. L'export ne lit pas le masque.
  Pour le fondu à l'écran sans carte, une image dont le PTS est inconnu fait avancer le masque d'un pas
  nominal. Le premier PTS connu après elle reprend sur un pas nominal également. Une nouvelle présentation
  du même PTS connu ne fait pas avancer le masque.
- **Le journal de fin** dit ce que le masque a fait, à l'écran et au grade avant le warp, dès qu'une image
  a eu la carte : « éclats sur les effets (grade avant le warp) : N images gradées, … avec la carte de la
  scène, … avec le masque (… %), marge des éclats retenue hors effet … % en moyenne ; à voir : 1:23 (effet
  12 %, retenue 31 %), … ». Les moments « à voir » sont les trois images où l'effet sûr couvre la plus
  grande part des tuiles (2 % au moins), à 10 s l'un de l'autre au moins (`EffectTally`) : les revoir avec
  et sans `--effect-highlights` montre l'écart à l'œil.
- **Vérifier une image** : `--effect-mask-view` (essai, avec `--effect-highlights`) fait peindre le masque par la
  passe anime au lieu de l'image : l'image en gris sombre, les lumières (la carte des émetteurs, avant la
  part retenue) en rouge, l'effet sûr en vert, la marge retenue en bleu. Une lumière d'effet sort jaune,
  une lumière retenue magenta, un décor sans lumière bleu ; sans masque, ni vert ni bleu. La vue passe par
  la pile de LUT du lecteur et s'y lit (`grade_gpu_effects_test.cpp`). Chaque
  instantané dit au journal son image et le masque de celle-ci, celui de l'écran ou celui du grade avant
  le warp, retrouvé par son pts (« instantané … (image source à 16:20,042) : masque des effets (grade avant
  le warp) de 60 × 34 tuiles, effet sûr sur … % d'entre elles, marge des éclats retenue sur … % », ou
  « neutre » sans carte). Après un départ ou un saut, le masque part du neutre et descend en 0,7 s : lancer
  la lecture une dizaine de secondes avant le moment voulu. Pour comparer deux lectures (avec et sans
  `--effect-highlights`), `--pause-at=S` (essai) met en pause sur la première image source de pts S ou
  après, la même d'une lecture à l'autre ; l'instantané se prend ensuite, en pause, et son pts le
  confirme. Premier essai du PC (19/11, #926, l'écran gradait, capture 2 s après le départ à 16:41) :
  l'image de 16:43 sortait la même avec ou sans masque, sans qu'une capture puisse dire si la carte était
  là. Deuxième (#943) : la carte ne classait aucune tuile en effet (règle de la carte, reprise à part), et la
  vue sortait verte partout. Ces deux essais ont joué sans la passe du masque : libplacebo écartait le hook
  après la première image (« User hook tried resizing non-resizable stage! » au journal) partout où l'image
  arrivait sans passe de mise à l'échelle à part, donc toujours au grade avant le warp (taille égale) et à
  l'écran sauf en agrandissant par spline36 ou EWA. L'alpha restait à 1 : la marge entière avant #943, puis
  « effet sûr partout ». La passe pose désormais sa taille (`effect_pass.cpp`), et les tests de rendu
  échouent dès qu'un hook est écarté (`graded_image`).

Porte (guide du plan) : l'outil de mesure du scintillement ne voit aucun scintillement de plus, le temps du
grade ne monte pas de plus de 0,3 ms, et le test à l'aveugle est gagné sur des scènes d'explosion et de
magie. `fx_rest` et les deux constantes de temps se règlent au banc.

### Rejeu des lueurs fixes sur la source SDR

La sonde CPU `tools/grade/emitters/probe_glow.py` approxime les cartes PQ à la taille du grade 4K à partir de
la source BT.709 déployée, avec un blanc de 203 nits. Elle mesure le contraste bloc-zone et la fraction de
directions où un cœur blanc présente une atténuation progressive et colorée. Le rejeu ne comprend ni SPAN,
ni le relèvement des cartes guidé par pixel, ni leur historique. Les valeurs servent à comparer les signaux
et à sélectionner des témoins pour le prochain essai.

| Source Re:Zero S4 épisode 18 | Région 1920×1080 (`x,y,l,h`) | Contraste bloc-zone p95 (PQ) | Couronne p95 au meilleur rayon (8, 16, 32 px source) |
|---|---|---:|---:|
| 983,000 s, corne | 931,97,65,213 | 0,092 | 44 % |
| 983,000 s, visage | 841,488,362,213 | 0,023 | 25 % |
| 1005,000 s, halo au bord supérieur | 450,0,198,114 | 0,045 | 13 % |
| 1005,000 s, main | 708,121,398,234 | 0,048 | 6 % |
| 969,674 s, reflet des cheveux | 1312,490,96,188 | 0,031 | 31 % |
| 969,674 s, visage | 999,699,517,286 | 0,064 | 31 % |

Aucun blanc de ces régions n’atteint le seuil de 0,20 PQ. À 1005 s, un seuil bloc-zone abaissé seul
admettrait la main autant que le halo. Le signal de couronne distingue mieux les deux dans cette image.
Il se confond encore avec le visage dans le plan à 969,674 s. Les directions hors champ sont écartées du
calcul pour mesurer le halo au bord. Il faut d’autres scènes annotées avant de choisir une règle de rendu.

```sh
ffmpeg -ss 1005 -i "$VIDEO" -map 0:v:0 -frames:v 1 -pix_fmt rgb24 halo.ppm
python3 -I tools/grade/emitters/probe_glow.py halo.ppm \
  --region halo=450,0,198,114 --region main=708,121,398,234
```

Dans la passe finale, le gain des éclats ne peut rien ajouter quand le niveau avant gain atteint déjà le pic
(`ajk_emit`). Un essai après détection doit relever les niveaux avant cette limitation et étudier la marge
des blancs immédiatement autour de l’émetteur. Pour mesurer l’écart des captures PQ, prendre les mêmes
PTS de sortie avec et sans le traitement. L’éclat fixe et le masque dynamique de la scène ont des témoins
distincts.

Un rejeu sur neuf images voisines de chaque témoin a ajouté une cohérence de teinte aux pentes de lueur.
Sur la grille au 1/32, la corne garde un p95 de 0,459 sur les neuf images. Le visage de la même scène
est à 0,123, l'aplat de contrôle à 0,136. Le halo au bord culmine à 0,145 et sa manche à 0,382.
Sur la capture HDR à 983,025 s, l'essai hors lecteur de la couronne annotée gagne 7,29 nits en médiane
et 11,32 au p95 des pixels modifiés. Le cœur blanc, le visage et les codes hors de la région annotée sont
identiques. Le canal modifié le plus clair est à 749 nits pour un pic contenu à 766 nits. Une exposition du
critère plein cadre détecte encore quelques faux anneaux. Le rendu de la couronne reste un prototype de banc.

Le mode `--directionnel`, sur une suite de PPM ordonnée par PTS, conserve les arcs partiels cohérents dont le
canal dominant garde au moins 93 % de sa valeur du premier au deuxième anneau. Il confirme la teinte sur
une image voisine et oublie l'historique à la coupe. Autour de 1005,005 s, il garde deux ou trois ancres
du halo au bord et ne retient ni la manche, ni la main, ni le visage. Les deux transcodages de contrôle
(CRF 24 et 32) conservent chacun deux ancres du halo. Un aplat synthétique conçu avec un plateau magenta
au bord déclenche encore le signal. Le mode reste un outil de mesure hors du grade du lecteur.

Dans la sonde, `--directionnel --profil-couronne` vérifie aussi, pour les arcs tronqués par le cadre,
que l'écart entre les deux canaux dominants grandit au moins de 0,010 le long de deux rayons voisins
entre le premier et le troisième anneau. Les sept témoins de plateau magenta passent de sept ou huit
ancres à zéro. Sur six images du halo réel avant la coupe, les comptes restent 3, 3, 3, 3, 2, 2. Les
transcodages CRF 24 et 32 gardent chacun deux ancres. Les ancres de la corne et les contrôles visage,
main et manche restent identiques. Après la coupe, la garde écarte aussi des candidats plein cadre
encore sans annotation. Elle reste disponible dans la sonde pour examiner ces cas.

### Rejeu du signal dynamique existant

Le rejeu CPU de `carte_rejeu` sur les paires 103 à 134 de l’archive `flux-carte-aura` (début 16:40)
retrouve 31 mesures photométriques sur 32. Le compteur de diagnostic compte 229 candidates sur 63 234
tuiles mesurées (0,36 %, avant les autres conditions de la classe Effet). Dix paires en ont au moins une.
Les quatre paires mesurées juste avant la paire sans mesure autour de 1005 s ont zéro candidate.
Les deux suivantes en ont 23 et 27. Ces valeurs distinguent l’absence de signal ponctuelle de l’activité
de la scène. Pour faire évoluer cette classification, comparer les tuiles réellement couvertes par un effet
mobile à des tuiles témoins sur une scène annotée.

Un rejeu contrôlé avec le flux matériel dans les deux sens a déplacé la planche de couronne de 8,
24 et 48 pixels à 1080p. À 24 et 48 pixels, la confirmation à position fixe perd les ancres et le
flux 4×4 les retrouve toutes (six et quatre). Une extinction de la couleur à luminance constante
retire toutes les ancres malgré un déplacement exact. Les grilles 2×2, 1×1 pleine image et 1×1 en
région retrouvent les mêmes ancres. Sur ces témoins, 4×4 suffit pour confirmer le trajet. Une
couronne présente et compatible dans l'image courante reste nécessaire pour autoriser un éclat.

Ces témoins ont servi à choisir le protocole sur des effets mobiles annotés en scène réelle.

### Effets mobiles sur quatre extraits réels

Le 21 novembre, le rejeu a suivi l'impact, le croissant, les arcs et le portail de Re:Zero, entre
1028,737 et 1037,329 s. Les 58 paires ont des ancres aux deux extrémités et passent le contrôle de
changement de plan. Les trois calculs NVOF utilisent les mêmes lumas de 960×540 issues du RGB SDR,
en qualité moyenne et sans indices temporels. Pour une ancre courante, l'essai cherche une couronne
de teinte compatible dans l'image précédente, transportée par le flux à moins de 16 pixels source.
Le trajet doit rester dans l'image et garder un écart de luma d'au plus 12 codes. Le traitement
requiert toujours un émetteur dans l'image courante.

| Grille NVOF | Confirmations supplémentaires dans les régions d'effet avec déplacement ≥ 16 px | Médiane NVOF |
|---|---:|---:|
| 4×4 | 63 | 0,402 ms |
| 2×2 | 67 | 0,920 ms |
| 1×1 | 71 | 2,568 ms |

Les 63 confirmations en 4×4 se répartissent en 5 sur l'impact, 2 sur le croissant, 43 sur les arcs
et 13 sur le portail. Aucune confirmation supplémentaire n'apparaît dans les régions de contrôle
pierre, visage et vêtement. Sur les arcs, le 4×4 perd aussi 33 confirmations fixes. Pour un essai
de rendu, conserver la confirmation fixe et ajouter celle des trajectoires d'au moins 16 pixels
qui passent les contrôles. La grille 4×4 donne 89 % du nombre de confirmations supplémentaires de
la grille 1×1, pour 16 % de sa durée médiane. Ces temps couvrent l'appel NVOF. La qualification
visuelle du grade et sa cadence composée restent à mesurer.

Une seconde exécution NVOF dans le sens inverse porte la médiane cumulée à 0,813 ms. Demander
une fermeture du trajet à 2 pixels source garde 47 des 63 confirmations supplémentaires,
sans retirer de confirmation dans les zones de contrôle parmi ces témoins. Le prochain essai
de rendu utilise donc le flux aller et conserve le contrôle de luma sur le trajet.

**Guider les lueurs mobiles (essai)** se règle dans HDR → Avancé, ou par `--guided-glows`.
La case est décochée par défaut. Sur les cartes qui fournissent la carte de scène et son coût
NVOF, le guide peut renforcer une lueur de la source SDR BT.709 gradée en HDR avant le warp.
Il suit la paire exacte et l'époque du lecteur. Une coupe, une carte tardive ou un grade coupé
laissent le grade suivre sa règle habituelle. Le guide reste disponible quand la case des éclats
par classe de la carte de scène est décochée.

En 1080p vers 4K HDR, SPAN Balanced et RIFE 4.25 ×8, le rendu reçoit 10 cartes sur 223 sources
gradées dans chacun des deux passages avec le guide sur les quatre effets Re:Zero. Les médianes
des trois étapes GPU sont d'environ 69 µs pour les agrégats, 11 µs pour les couronnes et 8 µs pour
le rapprochement. En ABBA, Wayland confirme toutes les images nouvelles des segments mesurés.
Les cadences sont de 140,58–142,81 i/s sans le guide et de 140,72–141,55 i/s avec le guide. Le
test Vulkan du masque vérifie le renfort local, la stabilité sur les zones témoins et le retrait
du guide en cours de rendu.

Un banc de flux 2×2 limite la recherche à deux rectangles alignés au plus, choisis à partir des
ancres de la source A. Il conserve les confirmations fixes et celles du flux 4×4. Sur 58 paires,
56 ont au moins une zone. Hors première exécution, le flux zoné prend 0,343 ms de médiane et
0,437 ms au p95, contre 0,920 ms de médiane pour le 2×2 complet dans la série précédente.
Il retrouve quatre des cinq grands déplacements que seul le 2×2 complet confirmait dans les
régions d'effet. Les régions témoins restent sans ajout. Dans ce banc, les régions sont prêtes
avant la soumission au pilote. Le raccord au lecteur doit conserver la carte 4×4 si la zone est
indisponible ou tardive. [Gestion des régions dans le SDK NVIDIA](https://docs.nvidia.com/video-technologies/optical-flow-sdk/nvofa-programming-guide/index.html#region-of-interest-roi)

Un prototype lance la session 2×2 sur des lumas indépendantes et conserve le 4×4 pour le grade.
En ABBA sur le même segment HDR, les quatre passages reçoivent les huit mêmes cartes 4×4 stables.
Les autres cartes varient déjà entre les témoins. Wayland confirme 140,12–141,31 i/s sans la
session secondaire et 139,84–140,85 i/s avec. Le p95 du flux 4×4 est de 0,85–0,87 ms chez les
témoins et 0,79–0,81 ms quand la session secondaire tourne. Les 68 tickets 2×2 interrogés par
le grade sont prêts, sur 173 lancés. Sur le microbanc à soumissions rapprochées à 2,5 ms, le
p95 du 4×4 monte de 0,50 à 0,71 ms avec la seconde session, sans écart sur les codes du flux.
La qualification du 2×2 comme source d'éclats reste ouverte.

Sur ces témoins, les quatre déplacements supplémentaires se trouvent dans le second rectangle
proposé. Le soumettre seul garde les quatre confirmations et couvre 42,8 % de la surface cumulée
des deux rectangles. Le flux zoné seul prend 0,302 ms de médiane sur 43 mesures après la chauffe.
Dans un autre passage jumelé à 2,5 ms, le p95 4×4 est de 0,592 ms sans la session 2×2 et de
0,530 ms avec. Les 58 cartes 4×4 gardent leurs codes. Le choix du second rectangle est lié à
ces témoins et demande une qualification sur d'autres scènes.

## A2 : décisions par plan
La lumière du plan (sa luminance moyenne) fixe la marge des éclats de la sortie SDR. Les surfaces gardent le
relèvement fixe (1,15) dans tous les plans : l'exposition par plan est retirée (C41-01).

## A3 : écarts au plan
Le lissage temporel existait déjà sur la carte de zone (`2-area.hook`). Tout le grade se fait à l'écran.

## A4 : ce qui manque
Aucun modèle de détection de visages n'est livré ni téléchargé : la règle « aucun fichier NVIDIA dans les
releases » et l'absence d'un modèle libre validé sur l'anime l'excluent pour l'instant. Avec un modèle, le
détecteur tournerait dans l'étage TensorRT à basse résolution, ses sorties passeraient par
`decode_faces`, `suppress_faces` et `FaceTracker` (remis à zéro aux coupes), et `face_exclusion`
multiplierait la carte des émetteurs par 1 − sa part.

## A5 : mesures d'émetteurs v2
Trois échelles : le pixel, le bloc 8 × 8 et une couronne de blocs à une distance de 2 à 4 (les voisins
immédiats, souvent la même lumière, n'y entrent pas). Une lumière domine sa couronne d'un diaphragme au
moins ; la porte de niveau admet le blanc (55 à 95 % du blanc de la source) ou une lumière saturée dès 30 %
(néon, écran) ; l'étincelle est un pixel qui domine son bloc d'un diaphragme et demi. Testée sur le halo,
l'étincelle, la chemise blanche, le visage et le néon. Elle juge les essais du shader et étiquette le jeu de
données du réseau (A6) ; le shader garde ses portes tant que la mesure sur ton PC n'a pas tranché.

## A6 : le réseau appris
`tools/grade/emitters/` : `labels.py` (la carte v2 en numpy, `--self-test` contre le C++ à 1e-4),
`dataset.py` (des images tirées des vidéos par ffmpeg, en tuiles 256 × 256 avec leur étiquette au 1/8 ;
corrections à la main dans `corrections.tsv`), `train.py` (un petit réseau convolutif, perte BCE, export
ONNX). Le contrat : entrée `pq` 1 × 3 × H × W en codes PQ BT.2020, sortie `emitters` 1 × 1 × H/8 × W/8.
L'entraînement demande PyTorch sur un PC ; l'intégration TensorRT attend un modèle entraîné et mesuré.
Aucun modèle n'entre dans une release sans ton accord.

## Peps de la méthode (04/11)

Retour de Tatoub : `--hdr-anime`, `--anime-shots` et `--anime-guided` sont plus propres que le grade actuel mais
manquent de contraste, de saturation et de peps. Trois réglages en ligne de commande, en %, 100 = la méthode telle
quelle : `--anime-contrast=N` (puissance de la luminance autour de 0,4 × le blanc, `an_punch` = (N − 100)/100),
`--anime-saturation=N` (chroma d'Oklab × N/100 à luminance gardée, atténuée vers le pic, sans canal négatif,
`an_chroma`) et
`--anime-highlights=N` (part de la montée des éclats, `an_spec`). Jamais écrits dans play.toml : les valeurs
retenues à l'œil deviendront le défaut de la méthode.

## Saturation en Oklab (12/11)

Le curseur Saturation écartait les canaux de la luminance en RVB linéaire : poussé, un bleu tournait vers le
violet (6 à 13° de teinte d'Oklab à 150 et 200 %), un orange vers le rouge. Il multiplie désormais la chroma
(a, b) d'Oklab par le facteur, puis remet la luminance BT.2020 d'origine par un facteur commun : la teinte
d'Oklab ne bouge plus (écart < 0,01° sur une simulation en Python de la passe), la luminance non plus. Un canal
qui passerait sous zéro fait reculer le facteur par dichotomie. À 100 %, la branche ne s'exécute pas : l'image
est identique bit à bit.

## Peau des visages (12/11, essai, éteint par défaut)

La carte des émetteurs exclut la peau (`skin_like`, audit F2) par sa couleur : teinte orangée de 10 à 52°,
saturation de 0,08 à 0,70. Une lampe à incandescence, une bougie ou un coucher de soleil tombent dans la même
plage et restaient éteints. L'option « Peau des visages (essai) » (Vidéo, réglages avancés du grade ; clé
`face_skin` de `[grade]` dans play.toml) resserre cette plage sur la peau des personnages du plan :

- la pré-analyse des plans (`media/shot_probe.h`) passe une image sur dix par la cascade de visages
  lbpcascade_animeface (`third_party/lbpcascade_animeface`, MIT), évaluée par `media/face_cascade.cpp` sans
  OpenCV, sur la luma réduite à 288 lignes et égalisée (fenêtre de 24 × 24, échelles de 1,1, cinq voisines) ;
  sur 75 images d'un clip, elle trouve les mêmes 18 visages qu'OpenCV ;
- la palette d'un visage est la médiane de 48 points sous ses yeux (30 à 70 % de la largeur du cadre, 55 à 85
  % de sa hauteur), mesurés comme le grade les voit (lumière BT.2020) ; le quart au moins doit avoir l'ordre
  R ≥ V ≥ B. Sur le même clip, les palettes d'un visage suivi sur neuf images restent entre 22 et 34° de
  teinte et 0,25 à 0,34 de saturation, et le plan garde 29,6° et 0,31 ;
- un plan garde jusqu'à trois teintes, chacune vue au moins deux fois (`media/faces.h`, `plan_skins`) et dans la
  plage large : la palette resserre la plage, elle ne l'élargit jamais. Le cache des plans les garde (version 6
  du fichier ; une autre variante quand l'option est allumée) ;
- le grade reçoit les teintes à la coupe, en sortie HDR comme SDR, et `skin_like` ne garde que 6° et 19 % de
  saturation autour d'elles (rien au-delà de 12° et 37 %).

Garde-fou : un plan sans visage trouvé garde la plage large. Risque à juger sur de vrais épisodes : un
personnage que la cascade ne voit pas (de profil, de dos, plus petit que 8 % de la hauteur) et dont la peau a
une autre teinte que celle des visages trouvés n'est plus protégé ; si sa peau est claire et isolée, elle peut
monter comme une lumière. Sous NVDEC réduit, la recherche décode à 512 × 288 au lieu de 256 × 144.

## Noirs profonds selon l'épisode (04/11, texte corrigé le 09/11 : A38-16)

Sous la méthode HDR anime, le curseur « Noirs profonds » est le maximum, atteint dans un épisode très clair :
la clé est la médiane des luminances moyennes des plans déjà analysés de l'épisode (`series_apl_of`,
`src/app/play/chain/plan/anime_shots.cpp`), ≥ 40 % du blanc SDR. L'effet descend en douceur jusqu'à 0 dans un épisode
très sombre (≤ 3 %). La clé est celle de l'épisode, pas celle du plan : elle ne bouge pas aux coupes, pour
que les mêmes cheveux sombres sortent au même niveau d'un plan à l'autre (P3.52). Une scène de nuit dans un
épisode clair reçoit donc l'effet entier ; ses détails sont gardés par le pied adouci de la pile (voir
« Niveaux à l'écran »), pas par ce curseur. Tant que rien n'est analysé, la clé vaut 25 % du blanc SDR et
l'effet 64 % du curseur.

## Sortie HDR ou SDR : elle suit le système (11/2026)

Demande de Tatoub : plus de bouton HDR. La « Méthode HDR » du menu, l'écran HDR de l'assistant et la clé
`hdr.engine` de `play.toml` sont retirés (un ancien fichier se lit encore, la clé est ignorée). À chaque
ouverture, `player_run.cpp` décide avec `system_hdr` (`src/app/play/chain/plan/host_facts.h`) :

| Situation | Sortie |
|---|---|
| HDR actif dans Windows ou le compositeur, crête ≥ 350 nits (`kMinHdrPeakNits`) | HDR10, grade anime guidé |
| Écran HDR, mais HDR coupé dans le système | SDR gradée |
| Écran qui se dit HDR, crête < 350 nits (pas de lumière pour les éclats) | SDR gradée |
| `--sdr` | SDR gradée |

Pendant la lecture, l'état est relu toutes les 2 s : allumer ou couper le HDR du système bascule la sortie en
direct, sans rouvrir la chaîne. Le pic visé (`hdr.peak`, avancé) reste un réglage.

Une source déjà HDR (PQ ou HLG) n'est jamais gradée : `render::decide_grade` la laisse neutre, le menu le dit
(« étalonnage sans effet : source HDR ») et la pré-analyse des plans, qui ne servirait qu'au grade, ne part pas
(`wants_shots`, `chain_shots.cpp`).

## Le grade à l'export (11/2026)

Demande de Tatoub : l'export garde le grade de la lecture. `export_grade` (`src/app/play/export/export_job.h`) décide :

| Export | Fichier |
|---|---|
| Grade coupé, ou source déjà HDR | l'image de la chaîne, à l'étiquette de la source (comme avant) |
| HEVC, AV1 ou sans perte (10 bits) | HDR10 : PQ BT.2020, grade au pic de 1000 nits (`kExportPeakNits`), mastering et MaxCLL annoncés |
| H.264 (8 bits, où le PQ ferait des paliers) | SDR BT.709 gradé, comme sur un écran SDR (exposant 2,4) |

`FrameExport` (`placebo_export.h`) tient son propre grade : la pile de LUT du look, la dernière passe vers le
pic du fichier au blanc de référence de 203 nits (le PQ passe tel quel, comme sous Windows), la cadence
exportée pour les lissages. Ce qui dépend de l'écran ou de la pré-analyse ne suit pas : ni vrai noir OLED, ni
limiteur de flashs, ni courbe par plan en SDR. Le puits CUDA (`export_sink.h`), qui écrit l'anneau tel quel
dans NVENC sans libplacebo, se refuse quand le grade est posé : l'export gradé passe par libplacebo.

## Plans et flashs (pré-analyse)

La pré-analyse (`media/shot_probe.h`) découpe la vidéo en plans devant la lecture ; le grade y lit la lumière de
chaque plan, l'interpolation ses coupes (`--shot-cuts`, donc aussi sans grade).

- **Découpe** (`media/shot_cutter.cpp`). Une coupe est un saut plus grand que 0,28, ou que 2,5 fois le mouvement
  récent. Ce mouvement se mesure entre dessins distincts : en animation tenue sur deux ou trois images, un
  panoramique reste un plan. Il est la plus haute de deux valeurs : la médiane des vingt-quatre dernières
  distances, et la tendance des huit dernières (droite de Theil-Sen prolongée d'un pas, idée de SVFI), qui suit
  un combat qui s'emballe. Un saut attend trois images avant d'être jugé : un éclair de une à trois images
  reste dans son plan. Après une image noire et unie, la première image qui ne l'est plus ouvre un plan : un
  fondu au noir suivi d'un fondu d'ouverture fait deux plans. Un plan dure au moins 160 ms (quatre images à
  24 i/s) : d'une rafale de coupes à une ou deux images d'écart (un éclair qui s'ouvre, une explosion), seule la
  plus forte reste. Un plan fini attend donc ce délai avant de sortir.
- **Flux optique de NVIDIA** (`media/probe_flow.h`, version 5 de l'analyse). Sur une carte NVIDIA, chaque image
  de la pré-analyse passe par le flux optique matériel (NVOF) face à la précédente, sur sa luma en 256 × 144, et
  donne la part de ses blocs texturés qui ne retrouvent pas leur contenu. Un saut de lumière dont presque tous
  les blocs se retrouvent (15 % ou moins sans correspondance : un éclair sur le même dessin, un panoramique
  fouetté) n'est pas une coupe. Un dessin que le flux ne retrouve pas (60 % ou plus), entre deux dessins
  distincts qui se retrouvaient (30 % ou moins), ouvre un plan même sous le seuil de lumière : deux plans aux
  mêmes couleurs. Un combat ou un fondu enchaîné, que le flux perd sur plusieurs dessins, ne coupent pas. Sans
  carte NVIDIA, sans pilote ou sur une image sans détail, la découpe est celle d'avant.
- **Flashs** (`media/flash_guard.h`, UIT-R BT.1702-2). Plus de trois flashs par seconde, chacun d'au moins 20 cd/m²
  sur un quart de l'écran, l'image sombre sous 160 cd/m², en lumière de sortie du grade : le pic du grade tombe à
  250 nits, jusqu'à une seconde après le dernier. La pré-analyse marque ces séquences d'avance, le plafond les
  prend dès leur première transition ; sans elle, l'analyse à l'ingestion le pose après ce qu'elle a vu
  (875 ms à 4 Hz). Rien en sortie SDR. Le plafond retire l'amplification du grade, il ne rend pas sûre une
  source déjà dangereuse. La case « Limiter les flashs rapides » (page Couleurs, `grade.flash_guard`, allumée
  par défaut) le coupe : les flashs gardent alors toute leur lumière. La version 3 de l'analyse refait les
  fichiers marqués sous l'ancien blanc du grade, plus bas, qui manquaient des flashs.
- **Cache** (`media/shot_cache.h`). Un fichier `.shots` par vidéo, avec la version de l'analyse et le chemin de
  décodage (logiciel ou NVDEC réduit) : un fichier d'une autre version se refait.
