# Aplats : la mesure M9

Piste C de l'ADR 0017 (§11) : envoyer les tuiles plates (ciels, murs, aplats) vers un agrandissement simple au lieu
de SPAN, d'après un masque calculé sur l'entrée. M9 mesure la part de l'image où c'est possible sans écart visible.
L'outil : `tools/bench/aplats.py`.

## La méthode

Des images réparties sur la vidéo, réduites à la hauteur de travail (540p, l'entrée de SPAN sur un écran 1080p),
passent par SPAN ×2 (ONNX sur le processeur) et par Catmull-Rom ×2, la passe de shader qu'on mettrait à sa place.
On compare par tuiles de 32 × 32 pixels de sortie : une tuile tient si son pire écart, sur les trois canaux, reste
sous un seuil en codes 8 bits. Le masque est l'étendue de luma (max − min) de la tuile d'entrée, 4 pixels de halo
compris : ce que le lecteur saurait calculer avant SPAN.

Le seuil utile est 4 codes. Même sur une tuile parfaitement plate, SPAN ne rend pas l'entrée à l'identique : il
ajoute une texture d'environ 0,35 code d'écart-type, sans biais de teinte (moyenne par canal sous 0,3 code), dont
le pire point atteint 2 à 2,7 codes. Un seuil de 1 ou 2 codes mesure cette texture, pas une perte d'image.

## Première mesure (2 décembre 2026)

`calibration.mkv` (1080p, 108 s), 16 images, SPAN Balanced Sharp b8f64 en FP16, processeur :

| Masque : étendue de luma ≤ | Part de l'image envoyée au chemin simple | Tuiles qui tiennent à 4 codes |
|---|---|---|
| 2 codes | 2,5 % | 100 % |
| 4 codes | 7,4 % | 99,9 % |
| 6 codes | 13,0 % | 98,6 % |
| 8 codes | 17,4 % | 97,4 % |
| 16 codes | 30,7 % | 91,7 % |

Sans masque, 45 % des tuiles tiennent à 4 codes, mais elles ne se reconnaissent pas sur l'entrée : au-delà d'une
étendue de 4 codes, la justesse descend sous 99 %.

Ce que ça dit, sur ce seul clip : un masque sûr envoie 7 % de l'image au chemin simple, 17 % en acceptant 2,6 %
de tuiles fausses. Le gain sur SPAN serait plus petit encore : une tuile calculée garde son halo, et les aplats
immobiles sont déjà repris par les dessins tenus. On est loin du seuil de 25 % fixé pour engager un prototype
(ADR 0017, §8).

## Ce qui reste

La mesure sur les épisodes du PC (Re:Zero 18, Chainsaw Man 08, Komi 01, Mob Psycho III 06), à 540p et 720p :

```sh
python3 tools/bench/aplats.py --model 2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx \
  --frames 48 --work 720 EPISODE.mkv [...]
```

Décision : si un masque sûr (justesse d'au moins 99 % à 4 codes) couvre moins de 25 % de l'image sur ces
épisodes, la piste C est écartée ; sinon, un prototype par tuiles derrière le masque de travail (§9).
