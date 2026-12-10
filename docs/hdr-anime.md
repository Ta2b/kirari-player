# Grade HDR anime

Un seul HDR ([ADR 0012](adr/0012-lecteur-simple.md)) : le grade anime. Il change les couleurs et les niveaux,
pixel par pixel, et n'invente aucun détail (choix de Tatoub, décembre 2026) : une courbe globale, la même pour
toute l'image et d'une image à l'autre. Shaders : `src/render/shaders/` (`anime-hdr-anime.hook`, puis la pile de
LUT, puis `anime-hdr-black.hook`) ; réglages de sortie : `src/render/output_tune.h`.

La détection des émetteurs (carte par blocs, étincelles, lueurs, mémoire, peau des visages) est retirée en
décembre 2026 : elle posait des taches et des lueurs blanches au hasard (export comparé, émetteurs à 0 : image
propre). Qu'une lumière brille plus qu'une chemise blanche reste le but ; le tiers haut de la plage lui est
gardé, pour un détecteur refait de zéro.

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
