# Grain AV1

Une source AV1 encodée avec synthèse de grain stocke une image débruitée et les paramètres du grain. Le lecteur
retire toujours ce grain au décodage : SPAN, la reprise des dessins tenus, TemporalFix et l'interpolation
travaillent sur l'image propre (le grain appliqué faisait tomber les paires reprises par SPAN de 99 % à 82 %).
L'écran remet ensuite le grain voulu par l'encodeur, à sa taille d'origine.

- Réglage **Grain** (Vidéo, 0 à 100 %, `[picture] grain`, en direct) : 0 % aucun grain, 100 % (le défaut)
  tout le grain de l'encodeur.
- Comment (`src/render/film_grain.cpp`, un hook libplacebo sur `RGB_INPUT`) : l'image est réduite à la taille de
  la source et repassée en YCbCr à sa profondeur, libplacebo y synthétise le grain, l'écart grainé − propre est
  agrandi (Catmull-Rom), dosé par le curseur et ajouté. Les images intermédiaires reçoivent un grain neuf.
- Mesuré (RTX 4070 Ti, Re:Zero réencodé en AV1 avec grain) : grain remis à 93 % de celui de FFmpeg, neutre en
  couleur, moyenne déplacée de moins de 0,2 niveau.
- Export : rendu par libplacebo, il retire le grain au décodage et le remet comme l'écran, au même réglage
  (`FrameExportSetup::grain_percent`). L'écriture directe par l'étage gpu (`export_sink.h`, sans libplacebo)
  ne prend pas une source AV1 quand le réglage Grain dépasse 0 : le rendu par libplacebo la remplace. Écartés : les paramètres de grain portés dans le fichier exporté (table de
  SVT-AV1, passage NVENC, AFGS1 en métadonnées T.35), que peu de lecteurs appliquent et qui décrivent un grain
  à la taille de la source, pas de l'image agrandie.
- Mesuré (RTX 4070 Ti, pilote 620.85.02, SVT-AV1 film-grain=12, chaîne SPAN + TemporalFix + RIFE + grade HDR,
  ABBA × 2) : en lecture, 158 i/s en mouvement sans grain contre 144 avec, p95 de 6,3 à 12,2 ms. Le grain
  coupe aussi le grade avant le warp : l'écran grade alors chaque image (composition de 0,1 à 0,8 ms). À l'export
  HEVC, même durée (9,3 s pour 575 images en 4K), fichier plus lourd de 19 %.
