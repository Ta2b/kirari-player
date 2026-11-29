# Winograd vertical C64 en Triton

Le noyau calcule deux lignes de sortie à partir de quatre lignes d'entrée. Les trois prises horizontales restent directes. Les poids des quatre composantes Winograd sont préparés en FP32, stockés en FP16, puis chargés une fois sur le GPU avant le chronométrage. Le noyau fuse la transformée d'entrée, les quatre sommes matricielles, la transformée inverse, le biais et la ReLU. En dehors de la tuile, le halo est nul, y compris pour une hauteur impaire.

Toutes les variantes ont les mêmes poids et activations que le C64 de Kirari. Le témoin Triton direct doit retrouver tous les codes de l'oracle CUDA direct. Le découpage à 31×17 exerce les tuiles incomplètes. À 960×540, chaque mesure GPU contient huit passages du noyau dans un graphe CUDA. Chaque variante a deux séries de 24 événements après chauffe, en ordre aller-retour, avec le verrou commun. Les JSON conservent les valeurs brutes, les erreurs par région et le code matriciel vérifié dans le SASS.

| Réglage sur RTX 4070 Ti | Médianes GPU | P95 GPU |
|---|---:|---:|
| CUDA direct historique | 416,51 µs | — |
| Triton direct dans le banc K16/K32 | 461,57 / 466,43 µs | 548,52 / 559,97 µs |
| Winograd M32 paires, N64, K32, quatre warps, une étape | 448,64 / 461,89 µs | 536,60 / 547,80 µs |
| Winograd M32/N64/K64 aplati, quatre warps, deux étapes | 466,05 / 476,35 µs | 545,64 / 599,96 µs |
| Winograd similaire avec halo relu via `tl.gather` | 694,59 / 694,72 µs | 825,23 / 804,31 µs |

Dans une confirmation restreinte, deux warps et un fragment K32 atteignent **446,72 / 435,14 µs**, p95 **529,67 / 531,56 µs**, face au Triton direct mesuré à 458,62 / 523,20 µs. Cette dernière médiane du témoin varie davantage d'un passage à l'autre. Le meilleur réglage reste environ 4–7 % au-dessus du CUDA direct historique (416,51 µs), dont le chronométrage a été fait séparément. Quatre warps en confirmation donnent 442,24 / 509,76 µs. Disposer les poids transformés en N×K au lieu de K×N rend le réglage à deux warps plus lent dans l'essai exploratoire (504,96 / 508,93 µs). Le découpage K16 multiplie les tours du pipeline. Le chargement unique du halo réduit les lectures redondantes, mais le déplacement des données entre fils coûte davantage dans cette formulation.

En accumulation FP16 et pleine taille, l'écart maximal au CUDA direct atteint 0,0078125 à l'intérieur et 0,00390625 sur les bords. Les RMS valent 0,00012875 et 0,00013028 respectivement, sans composante non finie. La variante FP32 descend à 0,00011413 et 0,00010502 RMS pour un temps de 618,88–625,86 µs. Winograd change l'ordre et la précision des arrondis. Le résultat est celui d'une seule couche.

## Reproduction

Depuis la racine du dépôt, avec Triton 3.8 et PyTorch CUDA. `fixture` contient `activations.f16` et `poids.bin`. `oracles` contient `SHA256SUMS` et les sorties CUDA direct des deux dimensions.

```bash
ulimit -c 0
python tools/bench/kernel_portable/triton_wino/bench.py \
    "$fixture" "$oracles" build/zml/mesures/portabilite-c64/triton-wino-rejeu \
    --temp /dev/shm --config rowm32n64k32w4s1 rowm32n64k32w2s1
```

[Essai initial](../../../../build/zml/mesures/portabilite-c64/triton-wino/rapport.json) ·
[Fragments K16/K32](../../../../build/zml/mesures/portabilite-c64/triton-wino-k/rapport.json) ·
[Halo partagé](../../../../build/zml/mesures/portabilite-c64/triton-wino-halo/rapport.json) · [Ordres de poids et warps](../../../../build/zml/mesures/portabilite-c64/triton-wino-poids/rapport.json) · [Confirmation](../../../../build/zml/mesures/portabilite-c64/triton-wino-confirmation/rapport.json)

## Confirmation avec une tuile de 64 paires

Une seconde exploration a essayé des tuiles plus longues et des groupes de 32 canaux de sortie, inspirés du tuilage Slang. Les groupes de 32 canaux ne gagnent pas ici. Le meilleur réglage conserve les 64 canaux avec **64 paires de pixels, K32, quatre warps et deux étapes**. Il atteint **365,12 / 367,17 µs**, p95 **458,71 / 446,50 µs**. La référence CUDA directe rechronométrée dans le banc des convolutions directes est de 398–405 µs. Les deux bancs utilisent des graphes de huit appels et la même fixture. [Mesures à 64 paires](../../../../build/zml/mesures/portabilite-c64/triton-wino-tuiles/rapport.json)

Dans le réseau complet, le réglage `network.py --body-winograd` remplace les 24 convolutions du corps. En 1080p → 4K, les deux médianes sont **14,41 / 15,43 ms** et le PSNR sur la capture atteint **67,35 dB** face au CUDA direct. Le Triton direct réglé obtient des temps proches et **78,12 dB** sur la même capture. [Réseau Winograd](../../../../build/zml/mesures/portabilite-c64/triton-span-tuned/winograd/rapport.json)
