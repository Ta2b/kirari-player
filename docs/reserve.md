# La réserve : la lecture en avance

Phase 2 de la refonte (ADR 0017 §11, piste A ; point d'accroche « Réserve » du §9). Le lecteur a le fichier entier :
pendant les plans faciles, la carte calcule en avance et range les images prêtes ; les plans durs y puisent. Le
budget devient la moyenne d'une scène, plus son pic.

## Principe : un export qui court devant la lecture

L'export rejoue déjà toute la chaîne (TemporalFix, SPAN, interpolation, grade) hors temps réel vers un encodeur
(`src/app/play/export/export_run.cpp`, `src/export/video_encoder.cpp`, NVENC avec envoi CUDA). La réserve en est
une variante : un export en tâche de fond, lancé à la position de lecture, qui écrit vers un flux en mémoire au
lieu d'un fichier. La lecture lit ce flux (NVDEC) tant qu'il est en avance, et calcule elle-même sinon. Aucune
chaîne en double à maintenir : la réserve et l'export partagent le même code, donc la même image.

## Ce qui est mesuré (M6, 1er décembre 2026, RTX 4070 Ti)

- HEVC NVENC sans perte, 4:4:4 10 bits, sortie SPAN 4K du clip de mouvement : 51 i/s à l'écriture (p1), 34 i/s à
  la relecture NVDEC, aller-retour identique au bit, 1,3 à 1,4 Gbit/s (environ 10 Go par minute).
- AV1 NVENC refuse le 4:4:4 ; `p410le` refusé par ce FFmpeg, `yuv444p16le` accepté.
- À mesurer : la 4050 (un seul NVENC contre deux), et un débit « visuellement sans perte » (QP fixe bas).

## Format

L'anneau d'affichage tient du RGBA16 ; l'écran reçoit au plus 10 bits. La réserve garde le RGB 10 bits de ce qui
s'affiche (gbrp10 ou YUV 4:4:4 10 bits sans perte) : identique à l'écran. Par défaut sans perte ; un cran
« visuellement sans perte » quand la mémoire manque (débit à mesurer, cible ~1,5 Go par minute).

## Étages

1. VRAM : quelques secondes, déjà décodées (l'anneau).
2. RAM : le flux encodé, quelques minutes (10 Go par minute sans perte).
3. Disque (NVMe) : le reste de l'épisode, puis le cache des épisodes revus et des génériques (identité de média,
   §9).

## Ce que la réserve change dans la lecture

- **Source des images** : la chaîne en direct, ou le flux de la réserve quand il couvre l'instant demandé.
  Un saut hors de la réserve repasse en direct et relance l'export devant la nouvelle position.
- **Qualité pilotée par la réserve** (politique, §9) : réserve pleine, l'export monte d'un cran (jusqu'à GMFSS) ;
  réserve qui baisse, il descend ; jamais d'image perdue. Le choix manuel de la chaîne reste dans Avancé.
- **Partage du GPU** : la lecture garde la priorité (voie `echeance`) ; l'export court sur la voie `avance` ou
  `fond`, et s'arrête quand la lecture manque de marge.

## Ce que le code fait déjà (vérifié le 2 décembre 2026)

- L'export tourne déjà en même temps que la lecture (`--keys=…:export-lossless`, les témoins de la refonte) :
  deux chaînes sur le même GPU, c'est le cas d'aujourd'hui.
- Il écrit progressivement un fichier temporaire caché, renommé à la fin (`src/export/partial_file.h`).
- FFV1 sans perte sort ~41 images 4K par seconde (504 en 12,1 s), mais sur tous les cœurs du processeur ;
  NVENC HEVC sans perte en P010 est exact au bit, sur le GPU, processeur libre.

D'où la forme la plus simple : la réserve est un export lancé à la position de lecture vers un fichier en
mémoire (tmpfs, `$XDG_RUNTIME_DIR`) ; quand il est assez en avance, la lecture bascule sa source vers ce fichier,
traitements éteints (l'image est déjà faite), l'audio restant celui de l'original. La bascule sans couture est
le point délicat : elle vit dans le lecteur (`src/app/play`).

## Limite trouvée : la cadence de l'écran (2 décembre 2026)

L'export part du début du fichier, à un facteur fixe (×2). La lecture en Auto calcule ses instants sur les
vsyncs de l'écran (165 Hz), calés sur le moment où la lecture a commencé. Un export d'avance devrait reproduire
cette grille et sa phase (pauses, VRR, rattrapages) : faisable, mais fragile.

D'où la forme recommandée : **la réserve ne porte que les étages à la cadence de la source** (TemporalFix et
SPAN, la grosse part du calcul, 24 images par seconde, indépendants de l'écran). L'interpolation reste en
direct (0,6 à 3 ms par instant). La réserve devient un lot d'images agrandies d'avance, dans l'étage
d'agrandissement (`src/app/play/chain/run/upscale_*`) :
- VRAM : quelques images 4K FP16 (~50 Mo chacune) ;
- au-delà, compressées par NVENC sans perte (P010, exact au bit) en RAM, relues par NVDEC ;
- calculées quand la chaîne a de la marge (plans faciles, dessins tenus), consommées quand elle n'en a plus.

L'export d'avance vers un fichier (ci-dessous) reste possible plus tard, avec la grille de l'écran.

Ce que cette forme couvre, et ne couvre pas :
- la qualité adaptative porte sur le cran de SPAN et de TemporalFix (Performance, Équilibre, Qualité ; bas,
  moyen, haut), choisi par le remplissage de la réserve ; l'interpolation, en direct, reste choisie comme
  aujourd'hui : GMFSS n'est pas « payé par la réserve » ;
- première forme : la VRAM seule, en FP16 exact (~50 Mo par image 4K : ~3 s sur 4070 Ti, moins d'1 s sur
  4050) ; la compression NVENC (10 bits au plus, donc plus exacte) vient ensuite, image déclarée ;
- la vraie difficulté : le décodage et l'étage doivent courir plusieurs secondes devant l'affichage (l'étage
  garde aujourd'hui 4 images en vol, RingStage::kMaxFrames) : c'est le flux des images de l'étage qui change.

## Profondeur utile : simulation (2 décembre 2026)

`tools/bench/reserve_sim.py` classe chaque image source d'un épisode en dessin tenu ou en image nouvelle (écart
moyen de luminance sous 0,7 niveau). Il simule ensuite une chaîne dont l'image nouvelle coûte r fois son
budget, qui saute une image qu'elle ne finirait pas à temps. Résultats sur Re:Zero 18, Chainsaw Man 08,
Komi 01 et Mob Psycho III 06 :
- 37 à 56 % d'images nouvelles ;
- à ×1,5, avec SPAN repris sur les dessins tenus, les images sautées passent de 5,7-11,8 % (4 images en vol)
  à 3,3-8,1 % avec 2 s de réserve, et à 0,1-4,9 % avec 15 s ;
- si TemporalFix tourne aussi sur les dessins tenus, la réserve ne rattrape plus rien au-delà de ×1,5. D'où
  #1092 : TemporalFix est sauté sur un dessin tenu repris.

## Première forme mesurée (2 décembre 2026) : non retenue

La branche `claude/reserve-v1` (essai `--reserve`) fonctionne ainsi :
- un second décodage du fichier court devant la lecture ;
- quand l'étage attend l'écran, il enfile TemporalFix puis SPAN de l'image à venir dans 24 emplacements de
  VRAM, sur une voie de plus basse priorité (`gpu::Lane::Ahead`), avec ses propres moteurs ;
- l'image arrivée en tête reprend son image stabilisée et sa sortie de SPAN.

Mesures sur RTX 4070 Ti, clip tenues-coupes, même binaire avec et sans `--reserve` :

| Cas | Sans réserve | Avec réserve |
|---|---|---|
| RIFE Auto, TemporalFix normal (en mouvement) | 85,1 i/s | 77,0 i/s ; 221 reprises sur 254 calculées |
| même chaîne, charge GPU de fond à 50 % | 48,6 i/s | 38,4 i/s ; 14 calculées, aucune reprise |
| ×2,5 fixe, TemporalFix fort, charge de fond | 11 sautées, 13 manquées | 48 sautées, 169 manquées ; 37 reprises sur 70 |

Pourquoi elle perd :
- le mode Rapide convertit déjà toute la marge du GPU en instants interpolés. La réserve prend cette marge au
  lieu d'une marge perdue ;
- cette forme double le travail : chaque image est ingérée et encodée deux fois (deux fenêtres de
  TemporalFix), et copiée trois fois ;
- sous charge, la moitié des images calculées d'avance sont dépassées avant d'être lues.

Ce qu'une forme suivante devra faire :
- un seul curseur source, que la lecture lit au lieu de le refaire : l'étage prend son image stabilisée et sa
  sortie de SPAN dans la réserve, par échange de tampons et non par copie, sans seconde fenêtre ;
- une politique qui ne remplit la réserve que si la marge serait perdue autrement (Rapide à son plafond,
  dessins tenus, fin de plan connue par la pré-analyse) ou si un plan lourd s'annonce.

## Étapes (une PR chacune, mesurée)

1. Le job de réserve : un export lancé à une position, vers un fichier de tmpfs, encodeur sans perte (NVENC sur
   NVIDIA pour laisser le processeur à la lecture, FFV1 sinon), arrêté et relancé à chaque saut.
2. La lecture d'un fichier qui grandit (le démultiplexeur attend au lieu de finir à la fin provisoire).
3. La bascule de source sans couture : de la chaîne en direct au fichier de réserve et retour, à un pts donné.
4. La politique : quand lancer, quel cran, quand s'arrêter ; les étages RAM puis disque.
   Le choix du cran est écrit (`src/chain/plan/reserve_policy.h`, règles pures et testées) : sous une seconde
   prête, le cran qui tient en direct, tout de suite ; sinon le cran ne change qu'aux coupes, gardé s'il tient
   encore 4 s avant ce minimum (ou la durée du plan qui s'ouvre, lue par la pré-analyse, à sa part de dessins
   tenus), monté d'un seul cran s'il tient 4 s de plus. Seuils déduits de la simulation, à régler
   en lecture quand la réserve sera branchée.
5. Le cache des épisodes revus et des génériques.

## Questions ouvertes

- Deux chaînes sur le même GPU (lecture et export) : mémoire de travail et voies ; mesure de la marge restante.
- L'audio reste lu du fichier : la réserve ne porte que la vidéo, à ses pts.
- Le grade HDR à l'affichage : la réserve garde l'image avant ou après le grade ? (avant : un changement de
  réglage ne la périme pas).
