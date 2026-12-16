# Interpolation

Le lecteur crée des images entre deux images de la source pour suivre la fréquence de l'écran.

| Moteur du mouvement | `[interpolation] engine` de `play.toml` | Moteur de calcul |
|---|---|---|
| RIFE 4.25, RIFE 4.22 lite | `rife` | CUDA, Vulkan |
| DistilDRBA v2 lite | `distil_drba` | CUDA, Vulkan |
| GMFSS Fortuna Union, seul | `gmfss_union` | CUDA, Vulkan |

RIFE 4.26 et 4.25 lite sont retirés (menu en novembre 2026, code, paquets et bancs en décembre 2026) : un
`rife_model` qui les nomme tombe sur 4.25 ou 4.22 lite (`src/chain/plan/interp_retired.h`). RIFE fusionné ne
prend plus de bloc réduit au-delà de 1/8, ni la colle entrelacée de 4.25 lite ; `--rife-model` lit un autre
fichier au remplissage de 64. Les mélanges RIFE/GMFSS sont abandonnés (cadence variable, 29 novembre 2026).

## Quand elle tourne

- Seulement aux cadences d'anime, 23,976 à 30 i/s à 0,5 % près (`anime_rate`, `src/chain/plan/source_fit.h`) ;
  une source à 50/60 ou à 12/15 i/s joue sans, en lecture comme à l'export.
- SPAN agrandit chaque image source une fois ; le réseau rend un flot et un masque, et le warp déforme les images
  agrandies à la taille de sortie.
- Les dessins tenus (une image identique à la précédente) ne refont pas de passe ; les coupes de la pré-analyse
  coupent l'interpolation.

## Mode Auto

Rapide (le défaut) n'a ni multiplicateur ni cadence visée : chaque image sort dès que le GPU peut la livrer à
l'instant où elle sera vue, à un écart au moins égal au temps de service mesuré × 1,10 (`src/core/free_rate.h`,
`free_grid.h`). Une image perdue à l'écran élargit cet écart (contre-pression) ; une carte qui ne suit plus du
tout coupe l'interpolation pour la vidéo (`motion_cut.h`, case « Turn off if the graphics card can't keep up »).
Sur écran à fréquence fixe, « Frame pacing » choisit Maximale (le défaut : le plus haut débit, à intervalles
irréguliers) ou Stable (un nombre entier de rafraîchissements entre deux images) ; sans effet en VRR. Sur une
RX 6500 et un écran 60 Hz : 50 i/s en Maximale contre 30 en Stable (mesuré).

La calibration de l'assistant joue la chaîne sur la carte, avec la stabilisation choisie par l'utilisateur, et
l'Auto suit ce qu'elle tient (`machine_calibration.h`) ; sans unités matricielles, elle mesure ArtCNN C4F16,
que l'Auto y joue. Sur la RTX 4070 Ti (écran 4K à 165 Hz, pilote 620.85.02, `kirari calibrate`, un passage,
15 décembre 2026), avec les réglages de Tatoub (stabilisation pleine taille, « Check the kernels » décochée) :
CUDA tient la source 1080p avec SPAN Balanced et RIFE 4.25 (149 i/s) ; Vulkan tient la 720p (148 i/s), pas la
1080p (6 à 15 i/s), parce que la case décochée laisse SPAN en sommes float : 26,6 ms par image au lieu de 15,4.
En lecture sous Vulkan, case cochée, la 1080p prend par image source SPAN 15,4 ms et la stabilisation 12,6 ms,
plus 4,2 ms de RIFE par instant : sans stabilisation, 106 i/s sans perte ; avec, 55,8 i/s en mouvement, mais
Rapide descend à 30 i/s en combat, là où le ×2 fixe tient 48 : presque plein, le GPU calcule des instants à la
place de sources qu'il pourrait montrer.

`--marginal-service` (essai, 15 janvier 2027) : le Rapide budgète chaque paire sur son coût fixe (stabilisation,
SPAN, grade avant le warp, avant la première image) et le coût d'une image, au lieu du temps de service moyen
qui dépend du nombre d'images qu'il a lui-même choisi (`core/free_split.h`). Mêmes images, cadence différente.
La source, presque gratuite, ne compte pas comme une image interpolée, et une paire réduite à sa source mesure
le coût fixe au lieu de le faire redescendre à l'aveugle. Sous CUDA, l'ABBA Q8 (RTX 4070 Ti, 165 Hz tenus) donnait
la première version, qui comptait la source, à −1,4 % d'images par seconde, dans le bruit. Sous Vulkan, la
simulation de `free_marginal_test.cpp` (coût fixe 27,4 ms, 5,4 ms par image interpolée, source 0,5 ms, 24 i/s)
passe de 1,28 à 1,93 image par paire en VRR, neutre à 165 Hz sans VRR (2,00 → 1,94), sans image en retard ;
saturée, les sources seules, à l'heure (déduit, pas mesuré). À décider sur un ABBA Vulkan de la chaîne de
Tatoub.

## Mesures de référence

Contre mpv-AnimeJaNai (RTX 4070 Ti, décembre 2026) : PSNR des images interpolées 22,48 dB contre 22,37 sur
182 paires ; ~4 ms par instant contre 27,9. GMFSS union tient mieux les rotations et panoramiques rapides à l'œil,
RIFE l'égale ou le bat en PSNR.
