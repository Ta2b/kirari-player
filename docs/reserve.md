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

## Étapes (une PR chacune, mesurée)

1. Le flux de réserve : écrire et relire des images 10 bits sans perte en mémoire (NVENC, NVDEC), test d'aller-
   retour au bit sur GPU.
2. L'export vers ce flux (un puits mémoire pour `export_run`), lancé à une position.
3. La lecture depuis la réserve : la source d'images qui lit le flux quand il est en avance.
4. La politique : quand lancer, quel cran, quand s'arrêter ; les étages RAM puis disque.
5. Le cache des épisodes revus et des génériques.

## Questions ouvertes

- Deux chaînes sur le même GPU (lecture et export) : mémoire de travail et voies ; mesure de la marge restante.
- L'audio reste lu du fichier : la réserve ne porte que la vidéo, à ses pts.
- Le grade HDR à l'affichage : la réserve garde l'image avant ou après le grade ? (avant : un changement de
  réglage ne la périme pas).
