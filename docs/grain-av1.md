# Grain AV1 : décoder sans, resynthétiser à l'affichage

Point d'accroche « Grain » (ADR 0017 §9, phase 4 du plan) : la forme, ce qui est codé et les mesures qui
décideront. Réglage **Grain** (Vidéo, 0 à 100 %, `[picture] grain` de `play.toml`, 100 par défaut) : le grain AV1 est toujours retiré avant la chaîne, 0 % n'en remet aucun, 100 % le remet en entier ; l'essai
`--grain-split` (avec `--debug`) vaut 100 %. L'export garde le grain du décodeur.

## Le problème

Une source AV1 encodée avec la synthèse de grain (`film-grain` de SVT-AV1, courant sur l'anime réencodé) ne
stocke pas le grain : elle stocke une image débruitée et des paramètres (graine aléatoire, gabarit
autorégressif, fonction d'échelle selon la luma). La norme fait appliquer ce grain après le décodage. Aujourd'hui,
le décodeur l'applique (dav1d par défaut, NVDEC aussi) et toute la chaîne voit l'image granuleuse :

- **SPAN** agrandit le bruit comme un détail : un grain deux fois plus gros, durci par le réseau ;
- **la reprise des dessins tenus** juge deux images différentes là où seul le grain change (graine nouvelle à
  chaque image) : la part des tenues reconnues baisse, et avec elle ce que libèrent SPAN, TemporalFix (#1092) et
  la réserve ;
- **TemporalFix** dépense sa passe à stabiliser un bruit que l'encodeur avait déjà retiré ;
- **l'interpolation** voit un grain qui ne suit pas le mouvement et l'étale dans ses images intermédiaires.

**Première mesure** (processeur, émulation de la règle de reprise de SPAN : pire bloc 16 × 16 de la luma à 720p,
seuil 0,70 niveau). Les 40 premières secondes de `calibration.mkv`, réencodées par SVT-AV1 1.7
(`film-grain=10`, débruitage de l'encodeur), décodées par dav1d :

| Décodage | Paires reprises par SPAN | Pire bloc médian |
|---|---|---|
| Source H.264 d'origine | 99,4 % | 0,04 |
| AV1, grain appliqué (aujourd'hui) | **82,1 %** | 0,62 |
| AV1, grain exporté (proposé) | 98,9 % | 0,00 |

Le grain met le pire bloc juste sous le seuil : une paire tenue sur six n'est plus reprise, sur un clip presque
immobile et un grain moyen. La règle de la pré-analyse (blocs 8 × 8 de la grille, seuil 6 codes) n'est pas
touchée (99,4 % des trois façons) : le grain y est moyenné. Le temps GPU et l'image restent à mesurer.

## L'état de l'art

- mpv avec `vo=gpu-next` : `--vd-lavc-film-grain=gpu` exporte les paramètres
  (`AV_CODEC_EXPORT_DATA_FILM_GRAIN`, `AV_FRAME_DATA_FILM_GRAIN_PARAMS`) et laisse libplacebo synthétiser le
  grain à l'affichage (`pl_frame.film_grain`, `pl_film_grain_from_av`).
- libplacebo applique le grain plan par plan, à la résolution du plan, avant l'agrandissement
  (`plane_film_grain`, `src/renderer.c`). Sur une image RVB, il prend G pour Y, B pour Cb et R pour Cr : des
  paramètres pensés pour du YCbCr y donneraient un grain coloré (vérifié dans les sources de libplacebo, pas à
  l'image).
- Ni l'un ni l'autre ne connaît une chaîne qui agrandit entre le décodage et l'affichage.

## La forme proposée

1. **Séparer** : le décodeur exporte les paramètres au lieu d'appliquer le grain ; `DecodedFrame` les porte
   (une structure simple de `core/`, sans FFmpeg). Toute la chaîne travaille sur l'image propre.
2. **Synthétiser l'écart à la taille de la source** : libplacebo applique le grain à l'image source propre, en
   YCbCr, comme le ferait le décodeur ; l'écart `grainée − propre` est le grain seul, déjà modulé par la luma
   d'origine. Une passe à 1080p, par image source.
3. **L'ajouter après SPAN** : l'écart, converti en RVB par la matrice de la source (l'écart est dans le même
   domaine gamma, la conversion est linéaire) et agrandi, s'ajoute à l'image agrandie. Le grain
   garde la taille voulue par l'encodeur.
4. **Images interpolées** : chacune prend l'écart de la source la plus proche, ou une graine nouvelle (à juger :
   un grain figé sur deux images d'affichage peut se voir à 165 Hz).
5. **Export** : la même chaîne, l'écart ajouté avant l'encodage.

Où : la séparation dans `media/` (décodeur) et `core/frame.h` ; la synthèse et l'ajout dans `render/`
(`grain.synthese`, ADR 0017), par libplacebo, sur Vulkan comme sur NVIDIA.

## Contre-arguments

- **La fréquence** : les sorties officielles d'anime sont surtout en H.264 et HEVC ; l'AV1 avec grain vient des
  réencodages. Le gain ne touche que ces sources.
- **Le coût** : une passe libplacebo à 1080p et une addition en 4K par image, environ 0,3 ms d'après la taille
  (supposé).
- **Une image différente de celle du décodeur** : le grain n'est plus agrandi par SPAN, c'est voulu, mais le
  rendu change ; il faut le juger à l'image, pas seulement en dB.

## Les mesures qui décident

Sur deux ou trois sources AV1 avec grain, aux mêmes PTS (`kirari-video-fidelity`) :

- la part de dessins tenus reconnus, avec et sans grain appliqué au décodage ;
- le temps GPU de la chaîne (nsys, ABBA) ;
- l'image : grain d'origine (décodeur, sans agrandissement) contre grain agrandi par SPAN (aujourd'hui) contre
  écart ajouté après SPAN (proposé), en plan fixe et en mouvement.

On garde si les tenues reconnues montent et si l'image proposée est jugée au moins égale ; sinon on supprime.

## Étapes

1. **Fait** : l'export des paramètres et leur transport dans `DecodedFrame` puis `RingFrame`
   (`core/film_grain.h`, `media/film_grain_av.h`), derrière l'essai daté `--grain-split`.
2. **Fait** : la resynthèse à l'affichage (`render/film_grain.h`), un hook de libplacebo sur `RGB_INPUT`, avant
   Anime4K, la netteté et le grade. L'image montrée est réduite à la taille de la source et repassée en YCbCr,
   libplacebo y synthétise le grain, l'écart en RVB est agrandi (Catmull-Rom) et ajouté. Le grade avant le
   warp se coupe sous grain (l'écran grade alors lui-même, après le grain). Les images intermédiaires reçoivent
   un grain neuf. Jugé contre libplacebo (`tests/unit/render/film_grain_gpu_test.cpp`, lavapipe) : à la taille
   de la source, 0,05 code d'écart pour un grain de 2,9 codes ; sur une image ×2 réduite de nouveau, 28 % de
   la force du grain (le bilinéaire en perdait 47 %).
3. **Fait** : le réglage Grain (2 décembre, décision de Tatoub). Le décodeur exporte toujours le grain AV1 au
   lieu de l'appliquer (AV1 seulement : le grain H.274 d'une H.264 ou HEVC reste appliqué). L'écran le
   redessine à l'intensité du réglage : l'écart ajouté est multiplié par elle (`FilmGrain::set_strength`). À
   0 %, il n'y a aucun grain, et le grade avant le warp reste en place. À 100 %, le défaut (tout ancien
   `play.toml` compris), il y a tout le grain de l'encodeur. `--grain=N` passe devant le réglage. Un changement
   recharge la vidéo.
4. Les mesures ci-dessus, au PC, et le jugement à l'œil de Tatoub, puis la décision : défaut à 100 % ou
   suppression. Une synthèse CUDA écrite à part (PR #1103, non fusionnée) mesurait 0,29 ms par image 4K sur
   RTX 4070 Ti, un grain neutre et 0,75 de l'amplitude de FFmpeg ; la version libplacebo, seule pour toutes les
   cartes, doit être mesurée de même.
5. L'export.
