# La réserve dans la chaîne

Côté chaîne de la réserve (`docs/reserve.md`, ADR 0017 §9 « Réserve », §11 piste A) : les pièges de l'étage
d'agrandissement pour qui l'y intègre. Le backend fournit le codec
d'un tenseur (NVENC/NVDEC, exact au bit) ; la chaîne décide quoi calculer en avance, où le garder et quand le
reprendre.

## Ce qui va en réserve

Les seuls étages à la cadence de la source : ingestion, TemporalFix, SPAN, et les mesures de la paire (écart de
blocs, coupe, dessin tenu). L'interpolation, le warp, le grade et l'écriture de l'anneau restent en direct : leurs
instants dépendent de l'écran (Auto, VRR, présentation), pas de la source.

La réserve ne sert que quand le warp passe après SPAN (`warps_spanned`, le cas d'une sortie 4K) : avant SPAN,
SPAN tourne sur chaque image interpolée et rien n'est à la cadence de la source.

Une entrée de réserve, par image source (`SourceId`, époque) :

- l'image agrandie **avant le grade** (un réglage du grade ne périme pas la réserve) ;
- l'image de travail (RGB FP16 à la taille de travail) et sa copie réduite pour RIFE, que l'interpolation lit ;
- les mesures de la paire qu'elle ferme (`PairScores`), et le plan de l'image.

## Ce que le code fait aujourd'hui, et ce qui change

`UpscaleStage` fait tout pour l'image en tête : ingestion, mesures, TemporalFix, SPAN (`span_current`, deux
tampons `spanned_`), grade avant le warp, interpolation, écriture. Il lit au plus une image en avance (`ahead_`),
plus la fenêtre de TemporalFix et de Smooth (`extra_frames`). Trois économies tiennent à cet ordre et doivent
survivre :

- SPAN par tuiles (`upscale_tiles.h`) : il part de l'image agrandie d'avant. En avance, l'ordre des sources est
  le même : la chaîne de tuiles reste valable tant que la réserve est remplie dans l'ordre et purgée à chaque
  saut.
- Le dessin tenu (`reuse_span_`) : l'entrée pointe sur celle de l'image d'avant, sans copie.
- Le grade avant le warp écrit dans le tampon de SPAN : il passe sur une copie à la sortie de la réserve (ou dans
  le warp), pour que la réserve reste avant le grade.

## Étapes (une PR chacune, testée sur le faux backend de `tests/unit/app/stage_rig.cpp`)

1. **Le point d'accroche, sans avance** : `SpanReserve` (`src/chain/run/span_reserve.h`) remplace les deux
   tampons `spanned_` par une file d'entrées indexée par source, de capacité 2. `deposer` et `prendre` ;
   comportement et image identiques (témoin au bit).
2. **L'avance en VRAM** : l'étage consomme les images décodées plus tôt (ingestion et SPAN dès qu'une image
   arrive et que la file a de la place), au lieu d'attendre qu'elle soit en tête. La capacité vient du budget
   de mémoire (M4 : 66,8 Mo par sortie 4K RGBA16F ; quelques secondes au plus). Le crédit rendu à la source et le
   saut d'une image passée (`passed`) suivent l'entrée de réserve, plus l'image décodée.
3. **La marge** : calcul en avance seulement quand l'instant affiché suivant n'est pas menacé (voie `avance`,
   priorité basse ; arrêt au premier retard). Mesure : images perdues et temps GPU, sur un clip à plans durs.
4. **La RAM par le codec** : au-delà de la VRAM, l'entrée est encodée (codec du backend) et relue à son tour.
5. **La politique** (§9) : le cran de SPAN et de TemporalFix choisi d'après la réserve, changé aux coupes.

Purges : saut, changement de réglage de SPAN ou de TemporalFix, changement de taille de travail, nouvelle époque.
