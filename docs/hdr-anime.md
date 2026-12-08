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

## Export

L'export garde le grade (`export_grade`, `src/app/play/export/export_job.h`) : HEVC, AV1 et sans perte en HDR10
(PQ BT.2020, pic de 1 000 nits) ; H.264 en SDR BT.709 gradé. Ni vrai noir OLED, ni limiteur de flashs, ni courbe
par plan à l'export.

## Pré-analyse

`media/shot_probe.h` découpe la vidéo en plans devant la lecture (`media/shot_cutter.cpp` : saut au-delà de 0,28
ou de 2,5 fois le mouvement récent, plan d'au moins 160 ms). Le grade y lit la lumière de chaque plan,
l'interpolation ses coupes.
