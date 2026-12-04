# Interpolation

Le lecteur crée des images entre deux images de la source pour suivre la fréquence de l'écran.

| Moteur du mouvement | `[interpolation] engine` de `play.toml` | Moteur de calcul |
|---|---|---|
| RIFE 4.25, RIFE 4.22 lite | `rife` | TensorRT (natif), Vulkan |
| DistilDRBA v2 lite | `distil_drba` | TensorRT (natif), Vulkan |
| GMFSS Fortuna Union, seul | `gmfss_union` | TensorRT (natif), Vulkan |

RIFE 4.26 et 4.25 lite ont quitté le menu : un `rife_model` retiré tombe sur le plus proche
(`src/chain/plan/interp_retired.h`). Les mélanges RIFE/GMFSS sont abandonnés (cadence variable, 29 novembre 2026).

## Quand elle tourne

- Seulement aux cadences d'anime, 23,976 à 30 i/s à 0,5 % près (`anime_rate`, `src/chain/plan/source_fit.h`) ;
  une source à 50/60 ou à 12/15 i/s joue sans, en lecture comme à l'export.
- SPAN agrandit chaque image source une fois ; le réseau rend un flot et un masque, et le warp déforme les images
  agrandies à la taille de sortie.
- Les dessins tenus (une image identique à la précédente) ne refont pas de passe ; les coupes de la pré-analyse
  coupent l'interpolation.

## Mode Auto

Rapide (le défaut) : un nombre constant d'images par image source dans chaque plan, calé sur l'écran (VRR par
demi-pas, sinon un facteur qui tombe juste). Stable le remplace là où Rapide ne tient pas. Si la chaîne prend du
retard, l'Auto baisse le multiplicateur.

## Mesures de référence

Contre mpv-AnimeJaNai (RTX 4070 Ti, décembre 2026) : PSNR des images interpolées 22,48 dB contre 22,37 sur
182 paires ; ~4 ms par instant contre 27,9. GMFSS union tient mieux les rotations et panoramiques rapides à l'œil,
RIFE l'égale ou le bat en PSNR.
