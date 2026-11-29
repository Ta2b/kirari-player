# CUDA direct, Winograd et HIPIFY

Le banc utilise l'activation réelle de la couche C1 de SPAN Balanced b8f64. Les conversions Perl et Clang portent sur la fermeture d'inclusions des vrais noyaux du lecteur. Le seul ajustement après traduction est le rétablissement de l'include et de l'expression E4M3 dans la branche FP8 NVIDIA. Le calcul FP16 conserve le code généré par HIPIFY.

Le lanceur `direct.cu` instancie la convolution directe. `winograd.cu` instancie le Winograd vertical F(2,3) CUDA de Kirari et son rangement de poids, avec les mêmes bandes de 128 lignes que le banc natif. `qualifier.py --direct` compare les trois Winograd au CUDA direct. Il vérifie tous les codes des sorties 31×17 et 960×540, mesure médiane et p95 avec des événements GPU sous verrou commun, puis conserve le SASS et le SHA du code machine de chaque fonction.

Sur la RTX 4070 Ti, les deux traductions du Winograd conservent les 1 888 instructions et les 96 `HMMA.16816.F16` de son binaire CUDA. Toutes les sorties traduites correspondent bit à bit à l'original Winograd. Le changement d'ordre des sommes de l'algorithme donne un écart RMS intérieur de 0,000129 contre le stencil direct sur la pleine activation. Les différences des temps entre les trois Winograd relèvent de la dispersion de la mesure puisque leur code machine est identique.

| Convolution 960×540 sur RTX | Médianes des passages | P95 des passages |
|---|---:|---:|
| CUDA direct | 424–473 µs | 502–538 µs |
| CUDA Winograd | 380–444 µs | 425–483 µs |
| HIPIFY Perl Winograd | 354–371 µs | 412–418 µs |
| HIPIFY Clang Winograd | 341–374 µs | 422–457 µs |

Chaque passage comporte 24 mesures d'un graphe CUDA contenant 12 convolutions. Les temps sont ramenés à une convolution, transferts et préparation des poids en dehors du chronomètre. Les deux blocs suivent l'ordre direct, Winograd CUDA, Winograd HIP, Winograd HIP, Winograd CUDA, direct. [Données Winograd](../../../../build/zml/mesures/portabilite-c64/hipify-winograd/rapport.json) · [Banc direct](../../../../build/zml/mesures/portabilite-c64/hipify/rapport.md)

## Compiler un C64 matriciel pour Radeon 860M

Les traductions Winograd brutes échouent avec le compilateur officiel ROCm sur gfx1152. Elles conservent les mêmes constructions PTX du stencil direct et une comparaison SIMD `__heq2_mask` indisponible sur cette cible. [Diagnostics du compilateur](../../../../build/zml/mesures/portabilite-c64/hipify-winograd/amd-officiel.json)

`c64_rdna.hip` est le port manuel du stencil direct pour la disposition de fragments RDNA 3.5. Il reprend les tuiles, le halo vectorisé en mémoire partagée avec pas de 72, le filtre KRSC et l'épilogue biais FP32/ReLU. Le corps de boucle utilise le builtin AMD FP16 M16×N16×K16, qui demande deux copies des entrées par wave32 et répartit les rangées paires/impaires entre les deux moitiés de la wave. Ces dispositions diffèrent de celles du M16×N8×K16 CUDA. Les seuils de clamp et le découpage de la somme en tranches successives de K16 sont conservés. Les poids et entrées restent sous les formats d'origine. [Guide AMD sur les dispositions WMMA RDNA3](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html)

Les six binaires HSACO compilés hors ligne ciblent `gfx1152` et contiennent `v_wmma_f16_16x16x16_f16`. Le groupe de calcul a 128 fils, quatre sous-groupes de 32, grille `ceil(width/largeur_tuile) × ceil(height/4)`. Les arguments, dans l'ordre, sont les quatre pointeurs GPU (activation, filtre, biais, sortie), puis `width` et `height` entiers 32 bits. Le compilateur ne déborde dans aucune de ces six variantes. Dérouler les neuf positions du filtre avait produit plus de mille débordements de registres dans les essais initiaux. La version conservée laisse la boucle extérieure et règle le déroulage de K.

| Tuile spatiale | Déroulage K | VGPR | LDS |
|---|---:|---:|---:|
| 16×4 | 1 | 91 | 15 552 octets |
| 16×4 | 2 | 75 | 15 552 octets |
| 16×4 | 4 | 124 | 15 552 octets |
| 32×4 | 1 | 131 | 29 376 octets |
| 32×4 | 2 | 179 | 29 376 octets |
| 32×4 | 4 | 253 | 29 376 octets |

Les sorties numériques et la vitesse restent à mesurer sur la Radeon. Les nombres de registres et la mémoire partagée orientent le choix des premières tuiles à tester.

```bash
# Compilation, sans exécution du GPU.
h="$PWD/build/rd-hipify/opt/rocm-7.2.0"
export LD_LIBRARY_PATH="$PWD/build/rd-hipify/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash tools/bench/kernel_portable/hipify/rdna.sh "$h" build/zml/mesures/portabilite-c64/hipify-rdna/tuiles

# Traduction et mesure de Winograd sur NVIDIA. Le banc direct doit déjà avoir produit cuda.so.
w=/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer
r="$PWD/build/zml/mesures/portabilite-c64"
py=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
ulimit -c 0
python3 -B tools/bench/kernel_portable/hipify/preparer.py "$w" "$h" /dev/shm/kirari-hipify-cuda12 "$r/hipify-winograd" --winograd
python3 -B tools/bench/kernel_portable/hipify/compiler.py "$r/hipify-winograd" "$h"
"$py" -B tools/bench/kernel_portable/hipify/qualifier.py "$r/hipify-winograd" \
    "$w/build/span-zml.caeXaa/mesure-f2-gemm" "$w/build/nvidia-specialise/reference-c64/sorties" \
    /dev/shm --direct "$r/hipify"
```
