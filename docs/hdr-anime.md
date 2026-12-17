# Grade HDR anime

Un seul HDR ([ADR 0012](adr/0012-lecteur-simple.md)) : le grade anime. Il change les couleurs et les niveaux,
pixel par pixel, et n'invente aucun détail (choix de Tatoub, décembre 2026) : une courbe globale, la même pour
toute l'image et d'une image à l'autre. Shaders : `src/render/shaders/` (`anime-hdr-anime.hook`, puis la pile de
LUT, puis `anime-hdr-black.hook`) ; réglages de sortie : `src/render/output_tune.h`.

## Détecteur d'éclats et lumières

L'ancienne détection (carte par blocs, étincelles, lueurs, mémoire, essais `--effect-*`) a été retirée en décembre
2026 (elle posait des taches blanches), puis refaite de zéro sur une pyramide gaussienne lisse multi-échelle
(`anime-hdr-anime.hook`), sans grille 8 × 8 ni mémoire temporelle, évaluée sur le signal SDR BT.709 propre avant
la pile de LUT :

- **Pyramide au 1/4 → 1/32, indépendante de la définition** (`AJG_EMIT_Q` au 1/4 de l'image, plafonnée à 480 × 270 :
  au-delà du 1080p, les prises de la source s'écartent d'autant, si bien que 1080p, 1440p et 4K voient le même champ ; puis flous séparables `FINE` au 1/4, `MED` au 1/8, `WIDE` au
  1/16 et `FAR` au 1/32) portant quatre canaux : niveau `maxRGB`, luminance BT.709, germe de cœur incandescent
  (`min(R,G,B) ≥ 0,64` avec `maxRGB ≥ 0,92`, complété par les néons purs et les cœurs feu/faisceaux orange-jaune
  très saturés) et couronne chromatique franche (incluant l'aura magique indigo/bleu-violet, hors tons peau
  pêche/rose, ciel bleu diurne et nuages azur).
- **Trois voies de confiance au 1/4** (`AJG_EMIT_M0`, puis lissage gaussien séparable `AJG_EMIT_MASK`) :
  1. *voie chromatique* : cœur dans une couronne locale (`FINE`/`MED`/`WIDE`), comblement du centre des gros
     faisceaux et explosions par encadrement continu sur deux rayons dans `WIDE` (sans jamais sauter une zone
     sombre ni lire la moyenne globale `FAR`), halo coloré semé par un cœur proche et panaches de feu ; les plans
     diurnes clairs, ciels de coucher de soleil vastes et grands flashs plein écran sont filtrés ;
  2. *voie blanche achromatique* : lumières blanches compactes très certaines (lasers blancs, orbes, phares en
     plan sombre, `FINE.g ≥ 0,97`, pic local contre `WIDE.g`), sans faux positif sur les fentes de ciel nuageux ;
  3. *voie nocturne colorée* : petites lumières colorées sans cœur blanc en scène sombre (`WIDE` et `FAR` sombres,
     haute luminance réelle, sans faux positif sur les vêtements ou visages rouges diffus).
- **Raffinement pleine définition et montée HDR** : la passe principale de `anime-hdr-anime.hook` module
  `AJG_EMIT_MASK` par la clarté du pixel (arrêt net sur les traits d'encre et les peaux voisines) et ajoute un
  complément d'aura fine froide (vert/cyan/magenta) autour d'un cœur fin. Le masque continu (0 à 1) voyage dans le
  canal alpha — préservé tel quel par `anime-hdr-look.hook` et par la table 3D `LookTable` — jusqu'à
  `anime-hdr-black.hook`, qui relève les émetteurs à teinte gardée dans la marge entre `kwin_surface` (400 nits
  par défaut) et le pic de l'écran (`kwin_peak`), avec une épaule douce au-dessus de 88 % du pic, puis remet
  `px.a = 1`.

### Place dans la chaîne vidéo

Le détecteur tourne dans `Grade`, toujours **après TemporalFix** (et après SPAN quand SPAN est actif), jamais sur
la source brute :

- **Lecture HDR10 ou SDR avec RIFE mouvement ou DistilDRBA** (sans Anime4K ni grain AV1) : le « grade avant le warp »
  (`PlaceboSourceGrader`, `src/chain/run/upscale_span.cpp`) exécute le grade complet — détecteur d'éclats et montée
  HDR compris — **une seule fois par image source**, juste après TemporalFix (et après SPAN quand il est actif) et
  avant le warp. Sans SPAN, il grade une copie de chaque source à la taille de travail (`graded_copies`,
  `src/chain/run/upscale_start.cpp`), TemporalFix compris ; DistilDRBA y prend sa variante mouvement (même graphe,
  warp final refait hors du réseau) pour que le warp lise ces copies. L'interpolateur warpe ensuite les images
  déjà gradées, dans l'espace de la sortie (PQ BT.2020 en HDR10) (3 canaux RVB, sans transporter de 4e canal de masque dans le ring, tout en préservant la
  crête des étincelles fines en mouvement).
- **Lecture sans « grade avant le warp »** (GMFSS, Smooth, RIFE en variante image — `--rife-image`, ou sous Vulkan
  sans le fusionné —, warp avant SPAN, sans interpolation, Anime4K ou grain AV1 actif) **et export**
  (`Grade::Target::Yuv`, passe `PREOUTPUT` avant encodage YCbCr) : le grade et le détecteur tournent sur chaque image présentée ou exportée,
  après l'interpolation. Sans interpolation, une image représentée à l'écran reprend sa composition gardée.

En sortie SDR aussi, depuis décembre 2026. Le grade de l'écran à chaque présentation y coûtait 20 % de la lecture
de Tatoub sous Vulkan (RTX 4070 Ti, Windows, pilote 621.14, rc.50 : 134,6 i/s sans grade, 108,3 avec). Mesure de
l'essai sur rc.51 (même poste, Nia Liston S01E06 à 300 s, 15 s par passage, cinq paires ABBA) : 97,9 → 111,0 i/s
en moyenne (+13 %), gagnant dans les cinq paires (+7,7 à +17,4) ; une première série sur une construction locale
donnait +12 %. La carte a dérivé de 90 à 107 i/s sans l'essai pendant la série : selon la règle stricte du banc,
l'écart du témoin dépasse l'effet. Gardé sur l'analyse par paires (t ≈ 7) et le mécanisme : 357 sources gradées
une fois au lieu de 1 455 à 1 600 présentations. SPAN et TemporalFix y gagnent aussi (17,0 → 15,2–15,6 ms, 10,0
→ 9,2 ms), avec moins de passes graphiques en même temps.

Une source est gradée avant que l'écran n'arrive à son plan : la première d'un plan prend le grade du plan
d'avant. En SDR, il n'en diffère que par `fs_apl`, donc par `tm_top`, qui ne courbe que le haut de la plage
(au-delà de 90 % du blanc des surfaces, `ajt_curve`) : moins de 0,5 % d'écart jusqu'au blanc des surfaces, et
rien au-dessus sans les éclats, coupés en SDR (`emit_strength = 0`). Mesuré : sous GPU logiciel (lavapipe, RIFE
4.22 lite, clip de lampes, quatre coupes), 0 pixel ne change aux coupes ; sur la RTX 4070 Ti (rc.51, capture 4K
de la première source après la coupe de 5:07,93), 51,5 dB face au grade de l'écran, 98,3 % des pixels à 2 codes
près, moyennes RVB à 0,07 code près. La mise en avance des grades de plan n'a donc pas été gardée (commit
c076c1945).

Warper séparément le masque comme 4e canal ajouterait +33 % de bande passante sur les tenseurs et risquerait un
désalignement aux frontières d'occlusion, sans gain face au grade avant le warp (lecture principale) et au coût
mesuré par image (+0,028 ms en 4K).

### Coût, limites et diagnostic

- **Coût mesuré (RTX 4070 Ti, 4K, `kirari_render_tests "[.mesure][emitters]"`)** : environ 0,55 ms avec table 3D ;
  le détecteur y ajoute moins de 0,03 ms (budget < 0,3 ms ; pyramide plafonnée à 480 × 270).
- **Sortie HDR10 uniquement** : en sortie SDR ou sous `--no-hdr-metadata` (sans `kwin_match`), `emit_on` vaut 0 et
  toutes les passes de la pyramide rendent aussitôt `vec4(0)`.
- **Limites connues** : les sources blanches achromatiques en plein jour lumineux sont volontairement traitées avec
  prudence (pour éviter tout faux positif sur les nuages, la neige et les vêtements blancs).
- **Réglage** : Vidéo > Image > Luminosité > « Lumières vives (expérimental) » (désactivé par défaut depuis le
  13 décembre 2026 : trop de peaux et de blancs pris pour des lumières ; grisé sur une source déjà HDR ou en
  sortie SDR), enregistré dans `play.toml` sous `[hdr]` (`bright_lights = true`), appliqué en direct. L'ancienne
  clé `emitters`, écrite activée dans chaque fichier, est ignorée : tout le monde repart éteint.
- **Options (`--debug`)** : `--no-emitters` coupe les éclats pour cette lecture seulement (le réglage enregistré
  n'est pas écrasé), `--emitters-mask` affiche la carte thermique du masque (lecture et export HDR10, outil de
  diagnostic : aucun réglage dans le menu).
- **Vérification** : `tests/unit/render/emitters_gpu_test.cpp` (276 assertions GPU) et validation visuelle sur
  31 extraits d'anime variés.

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

- Blanc des surfaces en % du pic de l'écran (`hdr.white_level`), 40 % par défaut (400 nits, le niveau de l'ancien
  Auto), le haut laissé aux lumières. À saturation égale, des blancs plus hauts délavent l'image : de 400 à 690
  nits, le rapport chroma / clarté Oklab des scènes claires baisse de 20 % (25 images, même grade, mesuré). De 20 à 100 % : plus bas, une image plus calme, qui ménage les dalles OLED qui baissent les
  grandes plages claires (ABL) ; plus haut, la courbe se détend vers l'identité et le haut des éclats s'écrête au
  pic. Les anciennes clés (`surface_level`, en % de la pile, et son Auto) sont ignorées.
- Couleurs étendues, toujours entières et sans réglage (choix de Tatoub : le grade HDR doit profiter du gamut de
  l'écran ; couper le grade rend les couleurs de la source). Le rendu restait presque tout dans le BT.709 de la
  source (99 % des pixels sur 25 images) quand l'écran affiche le P3. La dernière passe repose une couleur vive lue
  en BT.709 sur les primaires du P3 (comme le mode « saturation » de libplacebo) ; rien sur les gris, les tons
  pâles et la bande de teinte de la peau ; luminance gardée ; continue à la frontière du BT.709. Sur 6 images
  (lavapipe, mesuré) : chroma Oklab des pixels vifs +4 à +13 %, 21 à 38 % des pixels hors du BT.709 sur les
  scènes colorées, dérive de teinte au p95 de 1,5 à 6,5°, luminance inchangée. Sortie HDR seulement.
- Noir pur à 0 sous RVB 4, pied adouci jusqu'à RVB 48.
- Pas d'exposition par plan (elle faisait sauter un même décor entre deux plans) ; en SDR, la marge des éclats
  suit encore le plan.
- `tests/unit/render/grade_chain_gpu_test.cpp` vérifie ces niveaux sur les LUT livrées.

## Export

L'export garde le grade (`export_grade`, `src/app/play/export/export_job.h`) : HEVC, AV1 et sans perte en HDR10
(PQ BT.2020, pic de 1 000 nits) ; H.264 en SDR BT.709 gradé. Ni vrai noir OLED, ni limiteur de flashs (`flashs.md`), ni courbe
par plan à l'export.

## Pré-analyse

`media/shot_probe.h` découpe la vidéo en plans devant la lecture (`media/shot_cutter.cpp` : saut au-delà de 0,28
ou de 2,5 fois le mouvement récent, plan d'au moins 160 ms). Le grade y lit la lumière de chaque plan,
l'interpolation ses coupes.
