# Grain AV1 : retiré avant la chaîne, rendu à la fin

Phase 4 de la refonte (ADR 0017 §9, point d'accroche « Grain »). C'est une demande de Tatoub : un curseur « Grain »
de 0 à 100 % dans Vidéo > Général.

## Le problème

Une source AV1 peut porter un grain de synthèse (AV1 §6.8.20) : le grain n'est pas dans l'image codée mais décrit
par des paramètres, que le décodeur rajoute à la sortie. Aujourd'hui le décodeur l'ajoute, puis TemporalFix le
lisse, SPAN l'agrandit comme un détail (ou l'efface par endroits), et l'interpolation le mélange entre deux
images : il en reste un bruit déformé, différent d'une image à l'autre.

## La forme retenue

1. **Décodage sans grain.** `AV_CODEC_EXPORT_DATA_FILM_GRAIN` sur le contexte du décodeur. FFmpeg n'applique
   plus le grain, en logiciel comme sous NVDEC, et rend ses paramètres en données annexes de l'image
   (`AV_FRAME_DATA_FILM_GRAIN_PARAMS`). La chaîne travaille sur l'image propre, celle que l'encodeur a vue
   avant d'en retirer le grain.
2. **Les paramètres suivent la source.** Le thread source les range par `SourceId` dans une table que l'écran
   lit. Une `RingFrame` porte déjà `left` et `right` : l'image affichée prend le grain de sa source la plus
   proche (`right` à t ≥ 0,5). Les instants interpolés reçoivent ainsi un grain neuf à chaque vsync, comme une
   vraie image de cinéma, au lieu d'un mélange de deux grains.
3. **Synthèse à l'écran.** `pl_frame::film_grain` sur l'image du ring : libplacebo applique le grain AV1 dans
   `pl_render_image` (`shaders/film_grain.h`). Sur une image RGB, le vert tient le rôle de la luminance. C'est
   fait avant le grade et la sortie HDR, dans l'espace de la source.
4. **Le curseur.** Il multiplie l'amplitude du grain : les valeurs `scaling` des points de `points_y` et de
   `points_uv` sont multipliées par k ∈ [0, 1] (0 % : pas de grain, 100 % : le grain voulu par l'encodeur). Un
   grain plus fort que l'original n'est pas proposé. Il s'applique en direct, sans recharger la vidéo.

## Points à vérifier avant de livrer

- **Taille du grain.** libplacebo génère le grain à la résolution de la texture. Après SPAN ×2, le grain est
  deux fois plus fin que celui de la source. Première mesure : l'écart-type 16 × 16 d'un aplat, et l'œil de
  Tatoub, à 100 % contre mpv (grain appliqué à la source puis agrandi). Si la différence se voit, il faut le
  générer à la taille de la source, puis l'agrandir et l'ajouter (une passe de plus).
- **RGB contre YCbCr.** `uv_mult`, `uv_mult_luma` et `uv_offset` supposent Cb et Cr. Sur une image RGB, la
  chroma du grain prend une autre teinte. Mesure : la teinte moyenne du grain sur un aplat gris, contre le
  grain du décodeur.
- **NVDEC.** Vérifier que l'AV1 matériel rend bien les paramètres avec le drapeau, et ne les applique pas.
- **Export.** Il garde le grain à 100 % (le fichier doit ressembler à la source), sauf réglage contraire.
- **Sources sans grain de synthèse** (H.264, HEVC, AV1 sans paramètres) : rien ne change. L'estimation d'un grain
  pour ces sources (M8) reste hors de cette étape.

## Premier jet mesuré (2 décembre 2026, branche `claude/grain-av1`)

Clip AV1 fabriqué (SVT-AV1 `film-grain=20`, Re:Zero 18), capture 2560×1440, écart-type du résidu fin dans les
aplats, en niveaux 8 bits :
- grain du décodeur à la source : 0,91, neutre (R 0,89, V 0,77, B 1,05) ;
- chaîne actuelle, grain appliqué au décodage : 0,85, contre 0,83 sans grain. TemporalFix et SPAN l'effacent ;
- rendu par libplacebo sur l'image RGB du ring : sans profondeur de bits, la moyenne baisse de 42 niveaux.
  Avec 16 bits, l'amplitude se compte mal : 5 fois trop faible sans correction, 19 fois trop forte avec
  2^(16 − profondeur). Le grain sort vert (R 8,6, V 23,6, B 15,4), parce que le vert y tient la luminance.

Conclusion : le grain AV1 doit se synthétiser dans l'espace YCbCr de la source, à sa profondeur, et non sur le
RGB de l'écran. Deux conditions :
- **après le warp**, pour qu'aucun mélange de deux images ne l'étale : à l'écriture de l'image dans le ring
  (CUDA) ;
- **avant le grade HDR**, dans le domaine SDR BT.709 de la source. Quand le grade a lieu avant le warp
  (`source_grade.h`), l'écriture reçoit une image déjà gradée : il faut alors l'y appliquer avant le grade.
  Sinon, si un grade intervient, en repasser par le domaine de la source.

La forme visée : une synthèse AV1 exacte en CUDA, avec les gabarits filtrés calculés sur l'hôte par image
source (73 × 82 en luminance, quelques dixièmes de milliseconde), les décalages par bloc de 32 × 32 et la
fonction d'échelle. Elle est appliquée à la résolution de la source puis agrandie au plus proche, pour garder
la taille du grain. Référence : le grain de FFmpeg (`libavcodec/aom_film_grain.c`) à 100 %.

## Étapes

1. Le décodage sans grain et la table des paramètres par `SourceId`, derrière une option d'essai. Seul, il
   retirerait le grain : il ne passe pas par défaut avant l'étape 2.
2. La synthèse à l'écran et le curseur (`play.toml` `[video] grain`, en pourcents), avec i18n.
3. Mesures (taille et teinte du grain, contre mpv), puis activation par défaut à 100 %.
