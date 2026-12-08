# Grade HDR anime

Un seul HDR ([ADR 0012](adr/0012-lecteur-simple.md)) : le grade anime. Les surfaces gardent un relèvement fixe
d'un plan à l'autre ; seuls les émetteurs (lumières, éclats) montent. Shaders : `src/render/shaders/`
(`anime-hdr-anime/3-anime.hook`, puis la pile de LUT, puis `anime-hdr-black.hook`) ; réglages de sortie :
`src/render/output_tune.h`.

## Sortie HDR ou SDR

Elle suit le système (`system_hdr`, `src/chain/plan/hdr_output.h`), relu toutes les 2 s en lecture :

| Situation | Sortie |
|---|---|
| HDR actif dans le système, crête ≥ 350 nits | HDR10, grade anime |
| HDR coupé, ou crête < 350 nits, ou `--sdr` | SDR gradée |

Vidéo > Général > HDR : Auto (le défaut), Activé, Désactivé (`hdr_wanted`). Une source déjà HDR (PQ, HLG) n'est
jamais gradée.

Sous Windows, « Allumer le HDR du système pendant la lecture » (`video.system_hdr`, désactivé par défaut,
`windows_hdr.h`) allume le HDR du seul écran de la fenêtre au début d'une vidéo, sur un fil à part, puis le rend
tel qu'il était : à la fin de la vidéo, au changement d'écran, quand l'option ou la sortie HDR sont coupées, et au lancement suivant après un plantage
(`windows-hdr.txt`). La sortie passe en HDR10 au relevé suivant, comme pour une bascule à la main.

## Niveaux à l'écran (HDR10, écran de 1 000 nits)

- Blanc des surfaces en Auto : deux fois le blanc SDR du système, à l'écran (406 nits au blanc de référence de
  BT.2408, 203 nits ; sous KDE, deux fois sa luminosité SDR ; sous Windows, deux fois son curseur « luminosité du
  contenu SDR », relu en direct). Un diaphragme au-dessus du bureau, un sous les éclats ; jamais au-dessus de la
  pile seule (vers 70 % du pic, 690 nits). « Blanc des surfaces » (Auto, ou 30 à 100 % de la pile) le règle.
- Émetteurs posés après la pile, jusqu'au pic de l'écran (« Éclats » 100 % : 860 nits).
- Noir pur à 0 sous RVB 4, pied adouci jusqu'à RVB 48.
- Pas d'exposition par plan (elle faisait sauter un même décor entre deux plans) ; en SDR, la marge des éclats
  suit encore le plan.
- `tests/unit/render/grade_chain_gpu_test.cpp` vérifie ces niveaux sur les LUT livrées.

## Suivi des émetteurs

Une lumière qui flotte autour d'une porte (un néon qui varie, une lueur au grain, une image interpolée) ne
doit pas clignoter. La passe `2-hold.hook` garde, par bloc 8 × 8, la part de lumière de l'image précédente : un
bloc allumé garde ses portes plus basses (hystérésis, la segmentation à deux seuils de Didyk et al., EG 2008),
il faut qu'il baisse nettement pour s'éteindre. Un bloc dont le niveau saute de plus de 0,12 en PQ (coupe, objet
qui passe) repart sans mémoire : ni traînée derrière une lumière qui bouge, ni lumière gardée d'un plan à
l'autre. La mémoire garde sans jamais faire monter : la part gardée ne dépasse pas celle de l'image d'avant.
Avec les portes baissées seules, un bloc fixe à mi-porte (une peau, un blanc) montait d'image en image
(150 nits : +30 % en 30 images) et finissait en éclat, invisible sur une capture qui part sans mémoire. Recherche et suite (signature cœur et lueur, étincelles isolées, plafond par plan) : notes
« Éclats et lumières ». `grade_gpu_effects_test.cpp` vérifie la mémoire et son oubli à la coupe.

La constante de temps suit l'image que le grade voit (vérifié dans le code) : en HDR10, le grade avant le warp
(`chain/run/source_grade.h`) ne voit que les images source, à la cadence de la source ; en SDR, l'écran grade
chaque image, intermédiaires comprises, et lui donne la cadence mesurée de leurs pts (`VideoRate`) ; l'export,
sa cadence de sortie. Le lissage de la zone reste donc en secondes avec l'interpolation. La mémoire des blocs
n'a pas de durée (elle compare à l'image d'avant, quelle qu'elle soit). Reste : une représentation de la même
image sans composition gardée (cadence inconnue) refait le grade et raccourcit un peu le lissage.

## Essais de détection

Trois essais (`--debug`, au registre jusqu'au 15 février 2027), éteints par défaut : l'image ne change pas d'un
bit (vidage de 85 images du grade, PQ, HDR, SDR, mémoire comprise, comparé à la version d'avant sous lavapipe).
Leurs trois passes tournent toujours et rendent 0 sans eux : 0,8 ms sur 88 ms de grade par image sous lavapipe
en 1080p (mesuré ; sur un GPU, rien de visible, déduit).

- `--effect-halo` (`fx_halo`, « cœur + lueur ») : une lueur d'anime a une couronne qui décroît, une surface
  blanche un bord franc. `1-shape.hook` mesure par bloc la part des pixels à mi-chemin de l'écart (trait encré
  écarté) ; `2-rim.hook` porte cette douceur des bords clairs à l'échelle de la zone, celle à laquelle la passe
  anime juge l'isolement : l'essai à trois blocs voisins ne voyait que la frange d'une plaque. Bords francs : la
  lumière garde 40 % de sa part.
- `--effect-spark-context` (`fx_spark_ctx`) : une étincelle ne compte qu'avec une lumière dans son bloc ou un
  voisin, ou trois pics dans les 5 × 5 blocs (un reflet d'œil, un point de texte n'en ont pas).
- `--effect-cap` (`fx_cap`) : la part de l'image qui passe pour une lumière, mesurée par image (`2-shot.hook`,
  128 × 72 blocs) et lissée (~0,4 s, remise à la coupe) ; de 12 à 25 %, la montée s'efface. La pré-analyse ne la
  porte pas : sa grille de points (128 × 72) n'a ni la moyenne des blocs ni la zone du grade.

`grade_gpu_trials_test.cpp` les vérifie sur des mires. Mesuré sous lavapipe (instantanés fx-977 et fx-1006,
étiquettes d'exemple) : `--effect-halo` baisse la plaque franche de la mire, garde la lueur ; sur fx-977, le bras
cerné et la lueur de la main restent mêlés (la lueur violette entoure le bras) : bras 99 → 98 % de E > 0,5, lueur
36 → 24 %. Les deux autres ne changent rien à ces deux images (ni étincelle isolée, ni grande part émettrice) ; la
lanterne de fx-1006 n'est vue par aucune variante. Plan fixe : variance de E 0,00014, 0,00011 avec le halo. À
juger sur un banc étiqueté.

Banc (`tools/bench/eclats_banc.py`) :

1. extraire les instantanés : `cat eclats-effets.tar.zst.part* | zstd -dc | tar x` dans un dossier ;
2. y copier `tools/bench/eclats.exemple.toml`, l'étendre : `[[image]]`, rectangles `surface` (rien ne doit
   monter) et `lumière`, en pixels de l'image ; `[[suite]]` : une vidéo et un début, pour le scintillement ;
3. construire `kirari` (`linux-prefix` suffit : la carte ne dépend pas de la vitesse) ;
4. `python3 -I tools/bench/eclats_banc.py DOSSIER/etiquettes.toml --kirari=build/linux-prefix/src/app/kirari
   --out=RESULTATS` (Xvfb et Vulkan logiciel ; `--window=1920x1080` va plus vite, `--essais=halo` n'en prend qu'un) ;
5. lire `RESULTATS/resume.tsv` : part des pixels E > 0,5 par classe et par variante (but : faux positifs
   divisés par deux, vrais positifs gardés), variance de E et bascules d'une présentation à l'autre ;
6. la carte nue se voit avec `--effect-mask-raw` (R lumière, V lueur, B étincelle) ; `--effect-mask-view` la
   pose sur l'image.

## Export

L'export garde le grade (`export_grade`, `src/app/play/export/export_job.h`) : HEVC, AV1 et sans perte en HDR10
(PQ BT.2020, pic de 1 000 nits) ; H.264 en SDR BT.709 gradé. Ni vrai noir OLED, ni limiteur de flashs, ni courbe
par plan à l'export.

## Pré-analyse

`media/shot_probe.h` découpe la vidéo en plans devant la lecture (`media/shot_cutter.cpp` : saut au-delà de 0,28
ou de 2,5 fois le mouvement récent, plan d'au moins 160 ms). Le grade y lit la lumière de chaque plan,
l'interpolation ses coupes.
